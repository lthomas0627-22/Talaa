import SwiftUI
import HealthKit
import EventKit
import Combine

// MARK: - 1. Domain Models (The Data Contract)

struct SleepBreakdown: Codable, Sendable {
    let totalMinutes: Int
    let deepMinutes: Int
    let remMinutes: Int
    let coreMinutes: Int
    let awakeMinutes: Int
    let sleepEfficiencyPercent: Int
}

struct BiometricReadiness: Codable, Sendable {
    let hrvSDNNms: Double
    let hrv7DayBaselineMs: Double
    let hrvDeviationPercent: Double
    let restingHeartRateBPM: Int
}

struct CalendarCommitment: Codable, Identifiable, Sendable {
    var id: String { title + startISO }
    let title: String
    let startISO: String
    let endISO: String
    let durationMinutes: Int
}

struct AlertnessModelOutput: Codable, Sendable {
    let predictedAlertnessScore: Int // 0 - 100 scale
    let strainCategory: String       // "optimal", "moderate_strain", "high_fatigue"
    let schedulingDirective: String
}

struct UserSurveyValidation: Codable, Sendable {
    let subjectiveAlertnessRating: Int // 1 - 10 ground-truth label for model training
    let predictionDelta: Int           // Difference between model prediction and user feeling
}

struct TalaaUnifiedPayload: Codable, Sendable {
    let timestampISO: String
    let dataSource: String
    let sleepMetrics: SleepBreakdown
    let biometrics: BiometricReadiness
    let alertnessPrediction: AlertnessModelOutput
    let userValidationSurvey: UserSurveyValidation
    let todaysCommitments: [CalendarCommitment]
}

// MARK: - 2. Pipeline & Signal Processing Engine

@MainActor
final class TalaaPipelineEngine: ObservableObject {
    private let healthStore = HKHealthStore()
    private let eventStore = EKEventStore()
    
    @Published var statusMessage: String = "Pipeline ready. Sync live data or load a test preset."
    @Published var isAuthorized: Bool = false
    
    // Current State
    @Published var dataSourceLabel: String = "Simulator Preset (High Fatigue)"
    @Published var sleep = SleepBreakdown(totalMinutes: 310, deepMinutes: 35, remMinutes: 55, coreMinutes: 220, awakeMinutes: 30, sleepEfficiencyPercent: 91)
    @Published var biometrics = BiometricReadiness(hrvSDNNms: 38.2, hrv7DayBaselineMs: 52.0, hrvDeviationPercent: -26.5, restingHeartRateBPM: 67)
    @Published var commitments: [CalendarCommitment] = []
    
    // Use Case 1: Subjective Alertness Survey (1 - 10)
    @Published var userSubjectiveAlertness: Double = 4.0 {
        didSet { regenerateJSON() }
    }
    
    @Published var jsonOutput: String = ""
    
    init() {
        loadHighFatiguePreset()
    }
    
    // MARK: Heuristic Alertness Calculation (Use Case 1)
    var computedAlertness: AlertnessModelOutput {
        // Target 480 mins (8 hrs) sleep; weight restorative (Deep + REM) stages + HRV deviation
        let durationRatio = min(Double(sleep.totalMinutes) / 480.0, 1.1)
        let restorativeRatio = sleep.totalMinutes > 0
            ? Double(sleep.deepMinutes + sleep.remMinutes) / Double(sleep.totalMinutes)
            : 0.0
        
        // Normal restorative sleep is ~40-45% of total sleep
        let sleepScore = (durationRatio * 60.0) + (min(restorativeRatio / 0.40, 1.0) * 25.0)
        let hrvModifier = max(min(biometrics.hrvDeviationPercent * 0.5, 15.0), -20.0)
        
        let rawScore = Int(max(min((sleepScore + hrvModifier).rounded(), 100), 10))
        
        if rawScore < 55 || biometrics.hrvDeviationPercent <= -20.0 {
            return AlertnessModelOutput(
                predictedAlertnessScore: rawScore,
                strainCategory: "high_fatigue",
                schedulingDirective: "Fragment high-cognitive tasks into 30-min Pomodoro blocks with 10-min NSDR/recovery breaks. Do not drop mandatory deadlines."
            )
        } else if rawScore < 78 {
            return AlertnessModelOutput(
                predictedAlertnessScore: rawScore,
                strainCategory: "moderate_strain",
                schedulingDirective: "Front-load highest cognitive load work in the morning focus window; cap contiguous study blocks at 50 minutes."
            )
        } else {
            return AlertnessModelOutput(
                predictedAlertnessScore: rawScore,
                strainCategory: "optimal",
                schedulingDirective: "Physiological readiness is high. Schedule 90-minute deep-work blocks for complex problem sets and exam prep."
            )
        }
    }
    
    // MARK: Live Apple HealthKit + EventKit Ingestion
    func syncLiveDeviceData() async {
        statusMessage = "Requesting HealthKit & Calendar access..."
        
        // 1. Verify HealthKit Availability & Info.plist Safety
        let hasHealthKey = Bundle.main.object(forInfoDictionaryKey: "NSHealthShareUsageDescription") != nil
        guard HKHealthStore.isHealthDataAvailable(), hasHealthKey else {
            statusMessage = "HealthKit unavailable or missing Info.plist key. Using preset."
            return
        }
        
        let hkSuccess = await requestHealthKitAuth()
        
        // 2. Verify Calendar Info.plist Safety (Prevents crash if key wasn't added yet)
        let hasCalKey = Bundle.main.object(forInfoDictionaryKey: "NSCalendarsFullAccessUsageDescription") != nil
            || Bundle.main.object(forInfoDictionaryKey: "NSCalendarsUsageDescription") != nil
        
        var ekSuccess = false
        if hasCalKey {
            ekSuccess = await requestCalendarAuth()
        }
        
        isAuthorized = hkSuccess
        
        // 3. Query Sleep Stages, HRV, RHR, and Calendar
        let fetchedSleep = await queryLast24hSleep()
        let fetchedHRV = await queryLatestQuantity(id: .heartRateVariabilitySDNN, unit: HKUnit.secondUnit(with: .milli))
        let fetchedRHR = await queryLatestQuantity(id: .restingHeartRate, unit: HKUnit.count().unitDivided(by: .minute()))
        
        if fetchedSleep.totalMinutes > 0 {
            self.sleep = fetchedSleep
            self.dataSourceLabel = "Live Apple HealthKit"
        } else {
            // Simulator fallback if Health app has 0 recorded sleep samples
            self.sleep = SleepBreakdown(totalMinutes: 0, deepMinutes: 0, remMinutes: 0, coreMinutes: 0, awakeMinutes: 0, sleepEfficiencyPercent: 0)
            self.dataSourceLabel = "Live HealthKit (0 samples in Simulator)"
        }
        
        let currentHRV = fetchedHRV > 0 ? (fetchedHRV * 10).rounded() / 10 : 48.0
        let baselineHRV = 52.0
        let deviation = (((currentHRV - baselineHRV) / baselineHRV) * 1000).rounded() / 10
        
        self.biometrics = BiometricReadiness(
            hrvSDNNms: currentHRV,
            hrv7DayBaselineMs: baselineHRV,
            hrvDeviationPercent: deviation,
            restingHeartRateBPM: fetchedRHR > 0 ? Int(fetchedRHR) : 62
        )
        
        if hasCalKey && ekSuccess {
            self.commitments = fetchTodaysCalendarEvents()
        }
        
        regenerateJSON()
        statusMessage = fetchedSleep.totalMinutes > 0
            ? "Live HealthKit & Calendar payload synchronized!"
            : "Connected to HealthKit (Simulator database has 0 sleep records; use presets below to test)."
    }
    
    // MARK: Simulation Presets for Team Demos
    func loadHighFatiguePreset() {
        dataSourceLabel = "Simulator Preset: High Strain (Midterm Week)"
        sleep = SleepBreakdown(totalMinutes: 285, deepMinutes: 30, remMinutes: 45, coreMinutes: 210, awakeMinutes: 35, sleepEfficiencyPercent: 89)
        biometrics = BiometricReadiness(hrvSDNNms: 36.5, hrv7DayBaselineMs: 52.0, hrvDeviationPercent: -29.8, restingHeartRateBPM: 69)
        userSubjectiveAlertness = 3.0
        commitments = sampleCommitments()
        statusMessage = "Loaded High Strain preset (4h 45m sleep, -29.8% HRV)."
        regenerateJSON()
    }
    
    func loadOptimalPreset() {
        dataSourceLabel = "Simulator Preset: Optimal Recovery"
        sleep = SleepBreakdown(totalMinutes: 475, deepMinutes: 95, remMinutes: 110, coreMinutes: 270, awakeMinutes: 15, sleepEfficiencyPercent: 97)
        biometrics = BiometricReadiness(hrvSDNNms: 56.4, hrv7DayBaselineMs: 52.0, hrvDeviationPercent: 8.5, restingHeartRateBPM: 58)
        userSubjectiveAlertness = 9.0
        commitments = sampleCommitments()
        statusMessage = "Loaded Optimal Recovery preset (7h 55m sleep, +8.5% HRV)."
        regenerateJSON()
    }
    
    // MARK: JSON Serialization
    func regenerateJSON() {
        let prediction = computedAlertness
        let userRatingInt = Int(userSubjectiveAlertness.rounded())
        let delta = prediction.predictedAlertnessScore - (userRatingInt * 10)
        
        let payload = TalaaUnifiedPayload(
            timestampISO: ISO8601DateFormatter().string(from: Date()),
            dataSource: dataSourceLabel,
            sleepMetrics: sleep,
            biometrics: biometrics,
            alertnessPrediction: prediction,
            userValidationSurvey: UserSurveyValidation(
                subjectiveAlertnessRating: userRatingInt,
                predictionDelta: delta
            ),
            todaysCommitments: commitments
        )
        
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        if let data = try? encoder.encode(payload),
           let str = String(data: data, encoding: .utf8) {
            self.jsonOutput = str
        }
    }
    
    // MARK: Private HealthKit & EventKit Helpers
    private func requestHealthKitAuth() async -> Bool {
        var readTypes: Set<HKObjectType> = []
        if let sleepType = HKObjectType.categoryType(forIdentifier: .sleepAnalysis) { readTypes.insert(sleepType) }
        if let hrvType = HKObjectType.quantityType(forIdentifier: .heartRateVariabilitySDNN) { readTypes.insert(hrvType) }
        if let rhrType = HKObjectType.quantityType(forIdentifier: .restingHeartRate) { readTypes.insert(rhrType) }
        
        let store = self.healthStore
        return await withCheckedContinuation { continuation in
            store.requestAuthorization(toShare: nil, read: readTypes) { success, _ in
                continuation.resume(returning: success)
            }
        }
    }
    
    private func requestCalendarAuth() async -> Bool {
        let store = self.eventStore
        return await withCheckedContinuation { continuation in
            if #available(iOS 17.0, *) {
                store.requestFullAccessToEvents { granted, _ in
                    continuation.resume(returning: granted)
                }
            } else {
                store.requestAccess(to: .event) { granted, _ in
                    continuation.resume(returning: granted)
                }
            }
        }
    }
    
    private func queryLast24hSleep() async -> SleepBreakdown {
        guard let sleepType = HKObjectType.categoryType(forIdentifier: .sleepAnalysis) else {
            return SleepBreakdown(totalMinutes: 0, deepMinutes: 0, remMinutes: 0, coreMinutes: 0, awakeMinutes: 0, sleepEfficiencyPercent: 0)
        }
        
        let now = Date()
        let start = Calendar.current.date(byAdding: .hour, value: -24, to: now)!
        let predicate = HKQuery.predicateForSamples(withStart: start, end: now, options: .strictStartDate)
        let store = self.healthStore
        
        return await withCheckedContinuation { continuation in
            let query = HKSampleQuery(sampleType: sleepType, predicate: predicate, limit: HKObjectQueryNoLimit, sortDescriptors: nil) { _, samples, _ in
                let categorySamples = (samples as? [HKCategorySample]) ?? []
                var deep = 0.0, rem = 0.0, core = 0.0, awake = 0.0
                
                for sample in categorySamples {
                    let mins = sample.endDate.timeIntervalSince(sample.startDate) / 60.0
                    switch sample.value {
                    case HKCategoryValueSleepAnalysis.asleepDeep.rawValue:
                        deep += mins
                    case HKCategoryValueSleepAnalysis.asleepREM.rawValue:
                        rem += mins
                    case HKCategoryValueSleepAnalysis.asleepCore.rawValue,
                         HKCategoryValueSleepAnalysis.asleepUnspecified.rawValue:
                        core += mins
                    case HKCategoryValueSleepAnalysis.awake.rawValue:
                        awake += mins
                    default:
                        break
                    }
                }
                
                let totalAsleep = Int((deep + rem + core).rounded())
                let totalInBed = totalAsleep + Int(awake.rounded())
                let efficiency = totalInBed > 0 ? Int((Double(totalAsleep) / Double(totalInBed) * 100.0).rounded()) : 0
                
                continuation.resume(returning: SleepBreakdown(
                    totalMinutes: totalAsleep,
                    deepMinutes: Int(deep.rounded()),
                    remMinutes: Int(rem.rounded()),
                    coreMinutes: Int(core.rounded()),
                    awakeMinutes: Int(awake.rounded()),
                    sleepEfficiencyPercent: efficiency
                ))
            }
            store.execute(query)
        }
    }
    
    private func queryLatestQuantity(id: HKQuantityTypeIdentifier, unit: HKUnit) async -> Double {
        guard let quantityType = HKObjectType.quantityType(forIdentifier: id) else { return 0 }
        let sort = NSSortDescriptor(key: HKSampleSortIdentifierEndDate, ascending: false)
        let store = self.healthStore
        
        return await withCheckedContinuation { continuation in
            let query = HKSampleQuery(sampleType: quantityType, predicate: nil, limit: 1, sortDescriptors: [sort]) { _, samples, _ in
                if let sample = samples?.first as? HKQuantitySample {
                    continuation.resume(returning: sample.quantity.doubleValue(for: unit))
                } else {
                    continuation.resume(returning: 0)
                }
            }
            store.execute(query)
        }
    }
    
    private func fetchTodaysCalendarEvents() -> [CalendarCommitment] {
        let cal = Calendar.current
        let start = cal.startOfDay(for: Date())
        let end = cal.date(byAdding: .day, value: 1, to: start)!
        let predicate = eventStore.predicateForEvents(withStart: start, end: end, calendars: nil)
        let formatter = ISO8601DateFormatter()
        
        let events = eventStore.events(matching: predicate).map { event in
            let mins = Int(event.endDate.timeIntervalSince(event.startDate) / 60.0)
            return CalendarCommitment(
                title: event.title ?? "Untitled Event",
                startISO: formatter.string(from: event.startDate),
                endISO: formatter.string(from: event.endDate),
                durationMinutes: mins
            )
        }
        return events.isEmpty ? sampleCommitments() : events
    }
    
    private func sampleCommitments() -> [CalendarCommitment] {
        return [
            CalendarCommitment(title: "MATH 241 Lecture", startISO: "2026-10-29T10:00:00Z", endISO: "2026-10-29T10:50:00Z", durationMinutes: 50),
            CalendarCommitment(title: "NE 100 Midterm Study Block", startISO: "2026-10-29T13:00:00Z", endISO: "2026-10-29T15:00:00Z", durationMinutes: 120),
            CalendarCommitment(title: "Work Shift", startISO: "2026-10-29T16:00:00Z", endISO: "2026-10-29T20:00:00Z", durationMinutes: 240)
        ]
    }
}

// MARK: - 3. SwiftUI Interface

struct ContentView: View {
    @StateObject private var engine = TalaaPipelineEngine()
    @State private var copiedToClipboard = false
    
    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(spacing: 16) {
                    // Status Banner
                    HStack(spacing: 10) {
                        Image(systemName: "waveform.path.ecg.rectangle.fill")
                            .font(.title2)
                            .foregroundStyle(.indigo)
                        VStack(alignment: .leading, spacing: 2) {
                            Text(engine.dataSourceLabel)
                                .font(.caption.bold())
                                .foregroundStyle(.indigo)
                            Text(engine.statusMessage)
                                .font(.caption2)
                                .foregroundStyle(.secondary)
                        }
                        Spacer()
                    }
                    .padding(12)
                    .background(Color(.secondarySystemBackground))
                    .clipShape(RoundedRectangle(cornerRadius: 12))
                    
                    // Data Source & Preset Controls
                    VStack(spacing: 8) {
                        Button {
                            Task { await engine.syncLiveDeviceData() }
                        } label: {
                            Label("Sync Live HealthKit & Calendar", systemImage: "applewatch.radiowaves.left.and.right")
                                .font(.subheadline.bold())
                                .frame(maxWidth: .infinity)
                        }
                        .buttonStyle(.borderedProminent)
                        .tint(.indigo)
                        
                        HStack(spacing: 8) {
                            Button("Preset: High Strain") {
                                engine.loadHighFatiguePreset()
                            }
                            .buttonStyle(.bordered)
                            .font(.caption.bold())
                            
                            Button("Preset: Optimal Day") {
                                engine.loadOptimalPreset()
                            }
                            .buttonStyle(.bordered)
                            .font(.caption.bold())
                        }
                    }
                    
                    // Use Case 1: Alertness Prediction & Sleep Summary
                    VStack(alignment: .leading, spacing: 12) {
                        HStack {
                            Text("Use Case 1: Morning Alertness")
                                .font(.headline)
                            Spacer()
                            Text("\(engine.computedAlertness.predictedAlertnessScore)%")
                                .font(.title3.bold())
                                .foregroundStyle(scoreColor(engine.computedAlertness.predictedAlertnessScore))
                        }
                        
                        LazyVGrid(columns: [GridItem(.flexible()), GridItem(.flexible()), GridItem(.flexible())], spacing: 10) {
                            MetricTile(title: "Total Sleep", value: "\(engine.sleep.totalMinutes / 60)h \(engine.sleep.totalMinutes % 60)m")
                            MetricTile(title: "Deep + REM", value: "\(engine.sleep.deepMinutes + engine.sleep.remMinutes)m")
                            MetricTile(title: "HRV Delta", value: String(format: "%+.1f%%", engine.biometrics.hrvDeviationPercent))
                        }
                        
                        Text(engine.computedAlertness.schedulingDirective)
                            .font(.caption)
                            .padding(10)
                            .frame(maxWidth: .infinity, alignment: .leading)
                            .background(Color.indigo.opacity(0.08))
                            .clipShape(RoundedRectangle(cornerRadius: 8))
                    }
                    .padding()
                    .background(Color(.secondarySystemBackground))
                    .clipShape(RoundedRectangle(cornerRadius: 14))
                    
                    // Subjective Survey Validation (Model Training Input)
                    VStack(alignment: .leading, spacing: 8) {
                        HStack {
                            Text("User Validation Survey")
                                .font(.subheadline.bold())
                            Spacer()
                            Text("\(Int(engine.userSubjectiveAlertness))/10 Alertness")
                                .font(.subheadline.bold())
                                .foregroundStyle(.indigo)
                        }
                        Text("How alert do you actually feel right now? (Ground-truth training label)")
                            .font(.caption2)
                            .foregroundStyle(.secondary)
                        
                        Slider(value: $engine.userSubjectiveAlertness, in: 1...10, step: 1)
                            .tint(.indigo)
                    }
                    .padding()
                    .background(Color(.secondarySystemBackground))
                    .clipShape(RoundedRectangle(cornerRadius: 14))
                    
                    // Unified JSON Context Payload Output
                    VStack(alignment: .leading, spacing: 8) {
                        HStack {
                            Text("LLM Context Payload (JSON)")
                                .font(.subheadline.bold())
                            Spacer()
                            Button {
                                UIPasteboard.general.string = engine.jsonOutput
                                copiedToClipboard = true
                                DispatchQueue.main.asyncAfter(deadline: .now() + 2) {
                                    copiedToClipboard = false
                                }
                            } label: {
                                Label(copiedToClipboard ? "Copied!" : "Copy JSON", systemImage: copiedToClipboard ? "checkmark.circle.fill" : "doc.on.doc")
                                    .font(.caption.bold())
                            }
                            .buttonStyle(.bordered)
                        }
                        
                        ScrollView(.horizontal, showsIndicators: true) {
                            Text(engine.jsonOutput)
                                .font(.system(.caption2, design: .monospaced))
                                .padding(10)
                        }
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .background(Color.black.opacity(0.06))
                        .clipShape(RoundedRectangle(cornerRadius: 8))
                    }
                    .padding()
                    .background(Color(.secondarySystemBackground))
                    .clipShape(RoundedRectangle(cornerRadius: 14))
                }
                .padding()
            }
            .navigationTitle("Talaa Engine")
            .navigationBarTitleDisplayMode(.inline)
        }
    }
    
    private func scoreColor(_ score: Int) -> Color {
        if score < 55 { return .red }
        if score < 78 { return .orange }
        return .green
    }
}

struct MetricTile: View {
    let title: String
    let value: String
    
    var body: some View {
        VStack(spacing: 4) {
            Text(title)
                .font(.caption2)
                .foregroundStyle(.secondary)
            Text(value)
                .font(.subheadline.bold())
        }
        .frame(maxWidth: .infinity)
        .padding(.vertical, 8)
        .background(Color(.systemBackground))
        .clipShape(RoundedRectangle(cornerRadius: 8))
    }
}

#Preview {
    ContentView()
}
