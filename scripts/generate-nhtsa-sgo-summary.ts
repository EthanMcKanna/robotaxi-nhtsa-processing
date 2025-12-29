/**
 * Generate a sanitized JSON summary from NHTSA SGO-2021-01 ADS incident reports CSV.
 *
 * Usage:
 *   npx tsx scripts/generate-nhtsa-sgo-summary.ts
 *   npx tsx scripts/generate-nhtsa-sgo-summary.ts --input path/to/file.csv
 *   npx tsx scripts/generate-nhtsa-sgo-summary.ts --adas-input path/to/adas.csv
 *
 * Output:
 *   output/nhtsa-sgo-2021-01-summary.json
 */

import fs from 'fs'
import path from 'path'
import { parse } from 'csv-parse/sync'
import { GoogleGenerativeAI } from '@google/generative-ai'
import dotenv from 'dotenv'

// Load environment variables
dotenv.config({ path: path.resolve(__dirname, '..', '.env') })

const GEMINI_API_KEY = process.env.GEMINI_API_KEY
const GEMINI_MODEL = 'gemini-3-flash-preview'

// Initialize Gemini client (null if no API key)
const genai = GEMINI_API_KEY ? new GoogleGenerativeAI(GEMINI_API_KEY) : null

// Types
type RawRecord = Record<string, string>

type ProviderKey = 'tesla' | 'waymo'

interface TopCount {
  key: string
  count: number
}

interface FaultAnalysis {
  faultAssignment: 'waymo' | 'other' | 'unclear'
  confidence: number  // 0-100
  reasoning: string   // 1-2 sentences
  scenarioType: string  // e.g., "rear-ended while stopped"
}

interface FaultScenario {
  scenario: string
  count: number
  examples: string[]
}

interface FaultSummary {
  totalAnalyzed: number
  waymoAtFault: number
  otherAtFault: number
  unclear: number
  waymoAtFaultRate: number
  otherAtFaultRate: number
  avgConfidence: number
  waymoFaultScenarios: FaultScenario[]
  otherFaultScenarios: FaultScenario[]
  generatedAt: string
}

interface IncidentDetails {
  id: string
  provider: ProviderKey

  // Report metadata
  reportId: string
  reportVersion: number
  reportType: string
  reportingEntity: string
  operatingEntity: string
  reportMonth: string
  reportYear: string
  submissionDate: string

  // Vehicle / ADS details
  driverOperatorType: string
  automationFeatureVersion: string
  automationSystemEngaged: string
  engagementStatus: string
  adsEngaged: boolean
  withinOdd: string

  // Vehicle identification (redacted / non-PII)
  make: string
  model: string
  modelYear: string
  vinRedacted: string | null
  vinDecoded: string

  // Incident timing
  incidentDateRaw: string
  incidentDateISO: string | null // YYYY-MM-DD (month granularity -> day=01)
  incidentTime24h: string

  // Location
  latitude: number | null
  longitude: number | null
  address: string
  city: string
  state: string
  zipCode: string

  // Environment
  roadwayType: string
  roadwayConditions: string[]
  weather: string[]

  // Crash
  crashWith: string
  severity: string
  cpPreCrashMovement: string
  svPreCrashMovement: string
  svPrecrashSpeedMph: number | null
  anyAirbagsDeployed: string
  anyVehicleTowed: string
  passengersBelted: string
  contactAreasCp: string[]
  contactAreasSv: string[]

  // Evidence / reporting context
  sources: string[]
  dataAvailability: string[]
  investigatingAgency: string

  // Narrative
  narrative: string
  narrativeExcerpt: string
  narrativeIsTruncated: boolean

  // AI Fault Analysis (Waymo only)
  faultAnalysis?: FaultAnalysis
}

interface LatestIncident {
  id: string
  incidentDate: string
  submissionDate: string
  city: string
  state: string
  crashWith: string
  severity: string
  adsEngaged: boolean
  reportType: string
}

interface MonthlyData {
  month: string
  total: number
  adsEngaged: number
  adsNotEngaged: number
}

interface ProviderKpis {
  total: number
  last30d: number
  last90d: number
  adsEngagedRate: number
  mostRecentIncidentDate: string | null
  severityTop: TopCount[]
  crashWithTop: TopCount[]
  citiesTop: TopCount[]
  roadwayTypeTop: TopCount[]
  weatherTop: TopCount[]
  reportTypeTop: TopCount[]
  withinOddYesRate: number
  towedYesRate: number
}

interface ProviderData {
  kpis: ProviderKpis
  monthly: MonthlyData[]
  latest: LatestIncident[]
  faultSummary?: FaultSummary
}

interface SummaryOutput {
  schema_version: number
  generated_at: string
  source: string
  source_url: string
  providers: {
    tesla: ProviderData
    waymo: ProviderData
  }
}

interface ProviderIncidentsData {
  incidents: IncidentDetails[]
}

interface IncidentsOutput {
  schema_version: number
  generated_at: string
  source: string
  source_url: string
  providers: {
    tesla: ProviderIncidentsData
    waymo: ProviderIncidentsData
  }
}

// Parse month strings like "OCT-2025" or "NOV-2025" to Date
function parseMonthDate(dateStr: string): Date | null {
  if (!dateStr || dateStr.trim() === '') return null
  const match = dateStr.trim().match(/^([A-Z]{3})-(\d{4})$/i)
  if (!match) return null
  const monthNames: Record<string, number> = {
    JAN: 0, FEB: 1, MAR: 2, APR: 3, MAY: 4, JUN: 5,
    JUL: 6, AUG: 7, SEP: 8, OCT: 9, NOV: 10, DEC: 11,
  }
  const monthNum = monthNames[match[1].toUpperCase()]
  if (monthNum === undefined) return null
  return new Date(Date.UTC(parseInt(match[2]), monthNum, 1))
}

// Format Date to YYYY-MM
function formatYearMonth(date: Date): string {
  return `${date.getUTCFullYear()}-${String(date.getUTCMonth() + 1).padStart(2, '0')}`
}

// Format Date to YYYY-MM-DD (for JSON output)
function formatDateISO(date: Date): string {
  const y = date.getUTCFullYear()
  const m = String(date.getUTCMonth() + 1).padStart(2, '0')
  const d = String(date.getUTCDate()).padStart(2, '0')
  return `${y}-${m}-${d}`
}

// Determine provider from Reporting Entity
function getProvider(entity: string): 'tesla' | 'waymo' | null {
  const lower = entity.toLowerCase()
  if (lower.includes('tesla')) return 'tesla'
  if (lower.includes('waymo')) return 'waymo'
  return null
}

function getStr(raw: RawRecord, key: string): string {
  const v = raw[key]
  return (v ?? '').toString().trim()
}

function isYes(value: string): boolean {
  return (value ?? '').toString().trim().toUpperCase() === 'Y'
}

function parseNumberMaybe(value: string): number | null {
  const s = (value ?? '').toString().trim()
  if (!s) return null
  const n = Number(s)
  return Number.isFinite(n) ? n : null
}

function parseYesNoMaybe(value: string): boolean | null {
  const s = (value ?? '').toString().trim().toLowerCase()
  if (!s) return null
  if (s === 'y') return true
  if (s === 'n') return false
  if (s.startsWith('yes')) return true
  if (s.startsWith('no')) return false
  return null
}

function normalizeWhitespace(input: string): string {
  return (input ?? '').toString().replace(/\s+/g, ' ').trim()
}

function normalizeDriverOperatorType(input: string): string {
  return normalizeWhitespace(input).toLowerCase()
}

function isCommercialTestDriverType(input: string): boolean {
  return normalizeDriverOperatorType(input) === 'in-vehicle (commercial / test)'
}

function normalizeState(state: string): string {
  const s = normalizeWhitespace(normalizeRedactions(state))
  if (!s) return ''
  if (/^[a-z]{2}$/i.test(s)) return s.toUpperCase()
  return s
}

function normalizeSeverity(severity: string): string {
  const s = normalizeWhitespace(severity)
  if (!s) return 'Unknown'
  const lower = s.toLowerCase()
  // Precedence matters: "Property Damage. No Injured Reported" should classify as property damage.
  if (lower.includes('fatal')) return 'Fatality'
  if (lower.includes('serious')) return 'Serious injury'
  if (lower.includes('minor')) return 'Minor injury'
  if (lower.includes('property damage')) return 'Property damage'
  if (lower.includes('no injur')) return 'No injuries reported'
  if (lower.includes('unknown')) return 'Unknown'
  return s
}

function normalizeCrashWith(crashWith: string): string {
  const s = normalizeWhitespace(crashWith)
  if (!s) return 'Unknown'
  const lower = s.toLowerCase()
  if (lower.includes('other, see narrative') || lower === 'other') return 'Other'
  return s
}

function normalizeReportType(reportType: string): string {
  const s = normalizeWhitespace(reportType)
  return s || 'Unknown'
}

function normalizeRoadwayType(roadwayType: string): string {
  const s = normalizeWhitespace(roadwayType)
  return s || 'Unknown'
}

function normalizeLabelArray(values: string[]): string[] {
  return values
    .map((v) => normalizeWhitespace(v))
    .filter(Boolean)
    .map((v) => {
      // Commonly these come through as ALL CAPS column labels.
      if (v.toUpperCase() === v && /[A-Z]/.test(v)) {
        return v
          .toLowerCase()
          .replace(/\b([a-z])/g, (m) => m.toUpperCase())
      }
      return v
    })
}

// Standardize NHTSA placeholders / redactions
function normalizeRedactions(input: string): string {
  const s = (input ?? '').toString()
  if (!s) return ''
  // Collapse common placeholder strings to [REDACTED]
  return s
    .replace(/\[MAY CONTAIN PERSONALLY IDENTIFIABLE INFORMATION\]/gi, '[REDACTED]')
    .replace(/\[REDACTED[^\]]*\]/gi, '[REDACTED]')
    .replace(/\r\n/g, '\n')
    .trim()
}

function redactVin(vin: string): string | null {
  const v = normalizeRedactions(vin)
  if (!v) return null
  if (v === '[REDACTED]') return null
  // VIN is typically 17 chars; keep only last 4 if it looks like a VIN.
  const cleaned = v.replace(/[^A-Z0-9]/gi, '')
  if (cleaned.length === 17) return `*************${cleaned.slice(-4)}`
  // Otherwise, do not emit unexpected identifiers.
  return null
}

function collectYesFlagLabels(raw: RawRecord, prefix: string): string[] {
  return normalizeLabelArray(
    Object.entries(raw)
      .filter(([k, v]) => k.startsWith(prefix) && isYes(v))
      .map(([k]) => k.slice(prefix.length).trim())
      .filter(Boolean)
  )
}

// Check if ADS was engaged
function isAdsEngaged(raw: RawRecord): boolean {
  const engagementStatus = getStr(raw, 'Engagement Status').toLowerCase()
  // "Verified Engaged" means ADS was engaged
  return engagementStatus.includes('verified engaged') && !engagementStatus.includes('not engaged')
}

function clampText(text: string, maxChars: number): { value: string; truncated: boolean } {
  const s = normalizeRedactions(text)
  if (!s) return { value: '', truncated: false }
  if (s.length <= maxChars) return { value: s, truncated: false }
  return { value: s.slice(0, maxChars).trimEnd(), truncated: true }
}

function topCounts(map: Map<string, number>, limit: number): TopCount[] {
  return Array.from(map.entries())
    .map(([key, count]) => ({ key, count }))
    .filter((x) => x.key.trim() !== '')
    .sort((a, b) => b.count - a.count || a.key.localeCompare(b.key))
    .slice(0, limit)
}

// ============ AI FAULT ANALYSIS ============

async function analyzeIncidentFault(narrative: string, incidentId: string): Promise<FaultAnalysis | null> {
  if (!genai || !narrative || narrative.length < 50 || narrative.includes('[REDACTED]')) {
    return null
  }

  const model = genai.getGenerativeModel({ model: GEMINI_MODEL })

  const prompt = `Analyze this autonomous vehicle incident report and determine fault.

INCIDENT NARRATIVE:
${narrative}

Analyze the narrative and respond with a JSON object containing:
1. "faultAssignment": One of "waymo", "other", or "unclear"
   - "waymo" = The Waymo vehicle's actions directly caused or contributed to the collision
   - "other" = Another party (other vehicle, pedestrian, road conditions, animal, etc.) caused the collision
   - "unclear" = Not enough information to determine fault
2. "confidence": A number 0-100 representing how confident you are in the fault assignment
3. "reasoning": A brief 1-2 sentence explanation of why you assigned fault this way
4. "scenarioType": A brief categorization of the incident type (e.g., "rear-ended while stopped", "intersection collision", "lane change incident", "road hazard", "pedestrian conflict", "animal collision", "sideswipe", "backing collision", etc.)

IMPORTANT GUIDELINES:
- If the Waymo vehicle was stationary/stopped and hit by another vehicle, fault is typically "other"
- If the Waymo vehicle failed to yield, made an improper lane change, or violated traffic rules, fault is "waymo"
- Road hazards (potholes, debris) where no other party is involved should be "unclear" unless Waymo's navigation clearly caused the issue
- Multi-vehicle chain collisions where Waymo was stationary = "other"
- If another vehicle ran a red light or stop sign and hit Waymo = "other"
- Animal collisions where Waymo could not reasonably avoid = "unclear" or "other" depending on circumstances

Respond ONLY with a valid JSON object, no additional text or markdown.`

  try {
    const result = await model.generateContent(prompt)
    const response = await result.response
    const text = response.text().trim()

    // Parse JSON (handle potential markdown code blocks)
    const jsonMatch = text.match(/\{[\s\S]*\}/)
    if (!jsonMatch) {
      console.warn(`[${incidentId}] Could not parse Gemini response as JSON: ${text.slice(0, 100)}...`)
      return null
    }

    const parsed = JSON.parse(jsonMatch[0])

    // Validate and normalize the response
    const faultAssignment = ['waymo', 'other', 'unclear'].includes(parsed.faultAssignment)
      ? parsed.faultAssignment
      : 'unclear'

    return {
      faultAssignment,
      confidence: Math.min(100, Math.max(0, Number(parsed.confidence) || 50)),
      reasoning: String(parsed.reasoning || 'Unable to determine reasoning').slice(0, 500),
      scenarioType: String(parsed.scenarioType || 'Unknown scenario').slice(0, 100),
    }
  } catch (error) {
    console.error(`[${incidentId}] Gemini API error:`, error instanceof Error ? error.message : error)
    return null
  }
}

async function analyzeAllWaymoIncidents(
  incidents: IncidentDetails[]
): Promise<Map<string, FaultAnalysis>> {
  const results = new Map<string, FaultAnalysis>()

  // Filter to Waymo incidents with usable narratives
  const analyzable = incidents.filter(
    i => i.provider === 'waymo' &&
         i.narrative &&
         i.narrative.length > 50 &&
         !i.narrative.includes('[REDACTED]')
  )

  if (analyzable.length === 0) {
    console.log('No Waymo incidents with analyzable narratives found')
    return results
  }

  console.log(`\nAnalyzing ${analyzable.length} Waymo incidents with narratives...`)

  // Process in batches of 5 with 1 second delay between batches
  const BATCH_SIZE = 5
  const DELAY_MS = 1000

  for (let i = 0; i < analyzable.length; i += BATCH_SIZE) {
    const batch = analyzable.slice(i, i + BATCH_SIZE)

    const batchResults = await Promise.all(
      batch.map(incident =>
        analyzeIncidentFault(incident.narrative, incident.id)
          .then(result => ({ id: incident.id, result }))
      )
    )

    for (const { id, result } of batchResults) {
      if (result) {
        results.set(id, result)
      }
    }

    const processed = Math.min(i + BATCH_SIZE, analyzable.length)
    console.log(`  Processed ${processed}/${analyzable.length} incidents (${results.size} successful)`)

    if (i + BATCH_SIZE < analyzable.length) {
      await new Promise(resolve => setTimeout(resolve, DELAY_MS))
    }
  }

  return results
}

function generateFaultSummary(faultResults: Map<string, FaultAnalysis>): FaultSummary {
  const analyses = Array.from(faultResults.values())

  const totalAnalyzed = analyses.length
  const waymoAtFault = analyses.filter(a => a.faultAssignment === 'waymo').length
  const otherAtFault = analyses.filter(a => a.faultAssignment === 'other').length
  const unclear = analyses.filter(a => a.faultAssignment === 'unclear').length

  const avgConfidence = analyses.length > 0
    ? Math.round(analyses.reduce((sum, a) => sum + a.confidence, 0) / analyses.length)
    : 0

  // Aggregate scenarios
  const waymoScenarios = new Map<string, { count: number; ids: string[] }>()
  const otherScenarios = new Map<string, { count: number; ids: string[] }>()

  for (const [id, analysis] of faultResults.entries()) {
    const scenario = analysis.scenarioType
    const targetMap = analysis.faultAssignment === 'waymo'
      ? waymoScenarios
      : analysis.faultAssignment === 'other'
        ? otherScenarios
        : null

    if (targetMap) {
      const existing = targetMap.get(scenario) || { count: 0, ids: [] }
      existing.count++
      existing.ids.push(id)
      targetMap.set(scenario, existing)
    }
  }

  const formatScenarios = (map: Map<string, { count: number; ids: string[] }>): FaultScenario[] =>
    Array.from(map.entries())
      .map(([scenario, data]) => ({
        scenario,
        count: data.count,
        examples: data.ids.slice(0, 3),  // Top 3 example IDs
      }))
      .sort((a, b) => b.count - a.count)
      .slice(0, 10)  // Top 10 scenarios

  return {
    totalAnalyzed,
    waymoAtFault,
    otherAtFault,
    unclear,
    waymoAtFaultRate: totalAnalyzed > 0 ? Math.round((waymoAtFault / totalAnalyzed) * 100) : 0,
    otherAtFaultRate: totalAnalyzed > 0 ? Math.round((otherAtFault / totalAnalyzed) * 100) : 0,
    avgConfidence,
    waymoFaultScenarios: formatScenarios(waymoScenarios),
    otherFaultScenarios: formatScenarios(otherScenarios),
    generatedAt: new Date().toISOString(),
  }
}

// ============ MAIN ============

async function main() {
  // Parse arguments
  const args = process.argv.slice(2)
  let inputPath = path.resolve(__dirname, '..', 'SGO-2021-01_Incident_Reports_ADS.csv')
  const defaultAdasCandidates = [
    path.resolve(__dirname, '..', 'SGO-2021-01_Incident_Reports_ADAS (2).csv'),
    path.resolve(__dirname, '..', 'SGO-2021-01_Incident_Reports_ADAS.csv'),
  ]
  let adasInputPath = defaultAdasCandidates.find((candidate) => fs.existsSync(candidate)) ?? defaultAdasCandidates[0]
  
  const inputIdx = args.indexOf('--input')
  if (inputIdx !== -1 && args[inputIdx + 1]) {
    inputPath = path.resolve(args[inputIdx + 1])
  }
  const adasIdx = args.indexOf('--adas-input')
  if (adasIdx !== -1 && args[adasIdx + 1]) {
    adasInputPath = path.resolve(args[adasIdx + 1])
  }

  const outputDir = path.resolve(__dirname, '..', 'output')
  const summaryOutputPath = path.join(outputDir, 'nhtsa-sgo-2021-01-summary.json')
  const incidentsOutputPath = path.join(outputDir, 'nhtsa-sgo-2021-01-incidents.json')

  // Check input file exists
  if (!fs.existsSync(inputPath)) {
    console.error(`Error: Input file not found: ${inputPath}`)
    console.error('Please provide the NHTSA CSV file at the project root or use --input flag')
    process.exit(1)
  }

  console.log(`Reading ADS CSV from: ${inputPath}`)
  const csvContent = fs.readFileSync(inputPath, 'utf-8')

  const rawAdsRecords: RawRecord[] = parse(csvContent, {
    columns: true,
    skip_empty_lines: true,
    relax_column_count: true,
    relax_quotes: true,
  })

  console.log(`Parsed ${rawAdsRecords.length} ADS raw records`)

  let adasTeslaTestRecords: RawRecord[] = []
  if (fs.existsSync(adasInputPath)) {
    console.log(`Reading ADAS CSV from: ${adasInputPath}`)
    const adasContent = fs.readFileSync(adasInputPath, 'utf-8')
    const rawAdasRecords: RawRecord[] = parse(adasContent, {
      columns: true,
      skip_empty_lines: true,
      relax_column_count: true,
      relax_quotes: true,
    })

    adasTeslaTestRecords = rawAdasRecords.filter(
      (record) =>
        getProvider(getStr(record, 'Reporting Entity')) === 'tesla' &&
        isCommercialTestDriverType(getStr(record, 'Driver / Operator Type'))
    )

    console.log(
      `Parsed ${rawAdasRecords.length} ADAS raw records; included ${adasTeslaTestRecords.length} Tesla commercial/test incidents`
    )
  } else {
    console.log(`ADAS CSV not found at: ${adasInputPath}. Skipping Tesla commercial/test incidents.`)
  }

  const rawRecords: RawRecord[] = rawAdsRecords.concat(adasTeslaTestRecords)
  console.log(`Total raw records after ADAS supplement: ${rawRecords.length}`)

  // Dedupe: Group by incident key, keep highest version
  // Primary key: Same Incident ID if present, else Report ID
  const incidentMap = new Map<string, RawRecord>()
  
  for (const raw of rawRecords) {
    const reportId = getStr(raw, 'Report ID')
    const reportVersion = parseInt(getStr(raw, 'Report Version')) || 1
    const sameIncidentId = getStr(raw, 'Same Incident ID')
    const key = sameIncidentId?.trim() || reportId
    if (!key) continue
    
    const existing = incidentMap.get(key)
    const existingVersion = existing ? parseInt(getStr(existing, 'Report Version')) || 1 : -1
    if (!existing || reportVersion > existingVersion) {
      incidentMap.set(key, raw)
    }
  }

  const dedupedRaw = Array.from(incidentMap.values())
  console.log(`After deduplication: ${dedupedRaw.length} unique incidents`)

  // Group by provider
  const teslaRaw = dedupedRaw.filter((r) => getProvider(getStr(r, 'Reporting Entity')) === 'tesla')
  const waymoRaw = dedupedRaw.filter((r) => getProvider(getStr(r, 'Reporting Entity')) === 'waymo')

  console.log(`Tesla incidents: ${teslaRaw.length}`)
  console.log(`Waymo incidents: ${waymoRaw.length}`)

  // Helper to process provider data
  function processProvider(provider: ProviderKey, raws: RawRecord[]): ProviderData {
    const now = new Date()
    const thirtyDaysAgo = new Date(now)
    thirtyDaysAgo.setDate(thirtyDaysAgo.getDate() - 30)
    const ninetyDaysAgo = new Date(now)
    ninetyDaysAgo.setDate(ninetyDaysAgo.getDate() - 90)

    const incidents: IncidentDetails[] = raws.map((raw) => {
      const reportId = getStr(raw, 'Report ID')
      const sameIncidentId = getStr(raw, 'Same Incident ID')
      const reportVersion = parseInt(getStr(raw, 'Report Version')) || 1

      const incidentDateRaw = getStr(raw, 'Incident Date')
      const incidentDateObj = parseMonthDate(incidentDateRaw)
      const incidentDateISO = incidentDateObj ? formatDateISO(incidentDateObj) : null

      const narrativeClamped = clampText(getStr(raw, 'Narrative'), 6000)
      const excerptClamped = clampText(narrativeClamped.value, 360)

      const vinRedacted = redactVin(getStr(raw, 'VIN'))

      const latitude = parseNumberMaybe(getStr(raw, 'Latitude'))
      const longitude = parseNumberMaybe(getStr(raw, 'Longitude'))

      const svSpeed = parseNumberMaybe(getStr(raw, 'SV Precrash Speed (MPH)'))

      const roadwayConditions = collectYesFlagLabels(raw, 'Roadway-')
      const weather = collectYesFlagLabels(raw, 'Weather - ')
      const sources = collectYesFlagLabels(raw, 'Source - ')
      const dataAvailability = collectYesFlagLabels(raw, 'Data Availability - ')
      const contactAreasCp = collectYesFlagLabels(raw, 'CP Contact Area - ')
      const contactAreasSv = collectYesFlagLabels(raw, 'SV Contact Area - ')

      return {
        id: (sameIncidentId || reportId).trim(),
        provider,

        reportId,
        reportVersion,
        reportType: normalizeReportType(getStr(raw, 'Report Type')),
        reportingEntity: getStr(raw, 'Reporting Entity'),
        operatingEntity: getStr(raw, 'Operating Entity'),
        reportMonth: getStr(raw, 'Report Month'),
        reportYear: getStr(raw, 'Report Year'),
        submissionDate: getStr(raw, 'Report Submission Date'),

        driverOperatorType: getStr(raw, 'Driver / Operator Type'),
        automationFeatureVersion: getStr(raw, 'Automation Feature Version'),
        automationSystemEngaged: getStr(raw, 'Automation System Engaged?'),
        engagementStatus: getStr(raw, 'Engagement Status'),
        adsEngaged: isAdsEngaged(raw),
        withinOdd: getStr(raw, 'Within ODD?'),

        make: getStr(raw, 'Make'),
        model: getStr(raw, 'Model'),
        modelYear: getStr(raw, 'Model Year'),
        vinRedacted,
        vinDecoded: getStr(raw, 'VIN Decoded'),

        incidentDateRaw,
        incidentDateISO,
        incidentTime24h: getStr(raw, 'Incident Time (24:00)'),

        latitude,
        longitude,
        address: normalizeRedactions(getStr(raw, 'Address')),
        city: normalizeWhitespace(normalizeRedactions(getStr(raw, 'City'))),
        state: normalizeState(getStr(raw, 'State')),
        zipCode: normalizeRedactions(getStr(raw, 'Zip Code')),

        roadwayType: normalizeRoadwayType(getStr(raw, 'Roadway Type')),
        roadwayConditions,
        weather,

        crashWith: normalizeCrashWith(getStr(raw, 'Crash With')),
        severity: normalizeSeverity(getStr(raw, 'Highest Injury Severity Alleged')),
        cpPreCrashMovement: getStr(raw, 'CP Pre-Crash Movement'),
        svPreCrashMovement: getStr(raw, 'SV Pre-Crash Movement'),
        svPrecrashSpeedMph: svSpeed,
        anyAirbagsDeployed: getStr(raw, 'Any Air Bags Deployed?'),
        anyVehicleTowed: getStr(raw, 'Was Any Vehicle Towed?'),
        passengersBelted: getStr(raw, 'Were All Passengers Belted?'),
        contactAreasCp,
        contactAreasSv,

        sources,
        dataAvailability,
        investigatingAgency: getStr(raw, 'Investigating Agency'),

        narrative: narrativeClamped.value,
        narrativeExcerpt: excerptClamped.value,
        narrativeIsTruncated: narrativeClamped.truncated,
      }
    })

    // Parse dates and filter valid incidents for time-series work
    const withDates = incidents
      .map((incident) => {
        const incidentDateObj = incident.incidentDateRaw ? parseMonthDate(incident.incidentDateRaw) : null
        return { incident, incidentDateObj }
      })
      .filter((item) => item.incidentDateObj !== null)
      .sort((a, b) => b.incidentDateObj!.getTime() - a.incidentDateObj!.getTime())

    // KPIs
    const total = incidents.length
    const adsEngagedCount = incidents.filter((i) => i.adsEngaged).length
    const adsEngagedRate = total > 0 ? Math.round((adsEngagedCount / total) * 100) : 0

    const last30d = withDates.filter((item) => item.incidentDateObj! >= thirtyDaysAgo).length
    const last90d = withDates.filter((item) => item.incidentDateObj! >= ninetyDaysAgo).length

    const mostRecentIncidentDate = withDates.length > 0 
      ? formatDateISO(withDates[0].incidentDateObj!) 
      : null

    // Precompute “top” breakdowns for UI (fast rendering)
    const severityCounts = new Map<string, number>()
    const crashWithCounts = new Map<string, number>()
    const cityCounts = new Map<string, number>()
    const roadwayTypeCounts = new Map<string, number>()
    const weatherCounts = new Map<string, number>()
    const reportTypeCounts = new Map<string, number>()
    let withinOddYes = 0
    let withinOddTotal = 0
    let towedYes = 0
    let towedTotal = 0

    for (const incident of incidents) {
      const sev = normalizeSeverity(incident.severity)
      severityCounts.set(sev, (severityCounts.get(sev) || 0) + 1)
      const cw = normalizeCrashWith(incident.crashWith)
      crashWithCounts.set(cw, (crashWithCounts.get(cw) || 0) + 1)
      const cityKey = `${normalizeWhitespace(incident.city) || 'Unknown'}, ${normalizeState(incident.state) || ''}`.trim().replace(/,\s*$/, '')
      cityCounts.set(cityKey, (cityCounts.get(cityKey) || 0) + 1)
      const rt = normalizeRoadwayType(incident.roadwayType)
      roadwayTypeCounts.set(rt, (roadwayTypeCounts.get(rt) || 0) + 1)
      const rpt = normalizeReportType(incident.reportType)
      reportTypeCounts.set(rpt, (reportTypeCounts.get(rpt) || 0) + 1)

      for (const w of incident.weather) {
        const wKey = normalizeWhitespace(w)
        if (!wKey) continue
        weatherCounts.set(wKey, (weatherCounts.get(wKey) || 0) + 1)
      }

      const odd = parseYesNoMaybe(incident.withinOdd)
      if (odd !== null) {
        withinOddTotal++
        if (odd) withinOddYes++
      }

      const towed = parseYesNoMaybe(incident.anyVehicleTowed)
      if (towed !== null) {
        towedTotal++
        if (towed) towedYes++
      }
    }

    // Monthly aggregation
    const monthlyMap = new Map<string, { total: number; adsEngaged: number; adsNotEngaged: number }>()
    
    for (const { incident, incidentDateObj } of withDates) {
      const monthKey = formatYearMonth(incidentDateObj!)
      const existing = monthlyMap.get(monthKey) || { total: 0, adsEngaged: 0, adsNotEngaged: 0 }
      existing.total++
      if (incident.adsEngaged) {
        existing.adsEngaged++
      } else {
        existing.adsNotEngaged++
      }
      monthlyMap.set(monthKey, existing)
    }

    const monthly: MonthlyData[] = Array.from(monthlyMap.entries())
      .map(([month, data]) => ({ month, ...data }))
      .sort((a, b) => a.month.localeCompare(b.month))

    // Latest incidents (top 6)
    const latest: LatestIncident[] = withDates.slice(0, 6).map(({ incident, incidentDateObj }) => ({
      id: incident.id,
      incidentDate: formatDateISO(incidentDateObj!),
      submissionDate: incident.submissionDate || incident.reportMonth || '',
      city: normalizeWhitespace(incident.city),
      state: normalizeState(incident.state),
      crashWith: normalizeCrashWith(incident.crashWith),
      severity: normalizeSeverity(incident.severity),
      adsEngaged: incident.adsEngaged,
      reportType: normalizeReportType(incident.reportType),
    }))

    return {
      kpis: {
        total,
        last30d,
        last90d,
        adsEngagedRate,
        mostRecentIncidentDate,
        severityTop: topCounts(severityCounts, 6),
        crashWithTop: topCounts(crashWithCounts, 6),
        citiesTop: topCounts(cityCounts, 6),
        roadwayTypeTop: topCounts(roadwayTypeCounts, 6),
        weatherTop: topCounts(weatherCounts, 6),
        reportTypeTop: topCounts(reportTypeCounts, 6),
        withinOddYesRate: withinOddTotal > 0 ? Math.round((withinOddYes / withinOddTotal) * 100) : 0,
        towedYesRate: towedTotal > 0 ? Math.round((towedYes / towedTotal) * 100) : 0,
      },
      monthly,
      latest,
    }
  }

  function buildProviderIncidents(provider: ProviderKey, raws: RawRecord[]): IncidentDetails[] {
    const incidentMap = new Map<string, IncidentDetails>()
    // Reuse the same shaping logic as in processProvider by calling it and re-deriving incidents from raws.
    // We intentionally keep this separate output to avoid loading heavy narrative content in the default UI view.
    const tmp = raws.map((raw) => {
      const reportId = getStr(raw, 'Report ID')
      const sameIncidentId = getStr(raw, 'Same Incident ID')
      const reportVersion = parseInt(getStr(raw, 'Report Version')) || 1

      const incidentDateRaw = getStr(raw, 'Incident Date')
      const incidentDateObj = parseMonthDate(incidentDateRaw)
      const incidentDateISO = incidentDateObj ? formatDateISO(incidentDateObj) : null

      const narrativeClamped = clampText(getStr(raw, 'Narrative'), 6000)
      const excerptClamped = clampText(narrativeClamped.value, 360)

      const vinRedacted = redactVin(getStr(raw, 'VIN'))

      const latitude = parseNumberMaybe(getStr(raw, 'Latitude'))
      const longitude = parseNumberMaybe(getStr(raw, 'Longitude'))

      const svSpeed = parseNumberMaybe(getStr(raw, 'SV Precrash Speed (MPH)'))

      const roadwayConditions = collectYesFlagLabels(raw, 'Roadway-')
      const weather = collectYesFlagLabels(raw, 'Weather - ')
      const sources = collectYesFlagLabels(raw, 'Source - ')
      const dataAvailability = collectYesFlagLabels(raw, 'Data Availability - ')
      const contactAreasCp = collectYesFlagLabels(raw, 'CP Contact Area - ')
      const contactAreasSv = collectYesFlagLabels(raw, 'SV Contact Area - ')

      const incident: IncidentDetails = {
        id: (sameIncidentId || reportId).trim(),
        provider,

        reportId,
        reportVersion,
        reportType: normalizeReportType(getStr(raw, 'Report Type')),
        reportingEntity: getStr(raw, 'Reporting Entity'),
        operatingEntity: getStr(raw, 'Operating Entity'),
        reportMonth: getStr(raw, 'Report Month'),
        reportYear: getStr(raw, 'Report Year'),
        submissionDate: getStr(raw, 'Report Submission Date'),

        driverOperatorType: getStr(raw, 'Driver / Operator Type'),
        automationFeatureVersion: getStr(raw, 'Automation Feature Version'),
        automationSystemEngaged: getStr(raw, 'Automation System Engaged?'),
        engagementStatus: getStr(raw, 'Engagement Status'),
        adsEngaged: isAdsEngaged(raw),
        withinOdd: getStr(raw, 'Within ODD?'),

        make: getStr(raw, 'Make'),
        model: getStr(raw, 'Model'),
        modelYear: getStr(raw, 'Model Year'),
        vinRedacted,
        vinDecoded: getStr(raw, 'VIN Decoded'),

        incidentDateRaw,
        incidentDateISO,
        incidentTime24h: getStr(raw, 'Incident Time (24:00)'),

        latitude,
        longitude,
        address: normalizeRedactions(getStr(raw, 'Address')),
        city: normalizeWhitespace(normalizeRedactions(getStr(raw, 'City'))),
        state: normalizeState(getStr(raw, 'State')),
        zipCode: normalizeRedactions(getStr(raw, 'Zip Code')),

        roadwayType: normalizeRoadwayType(getStr(raw, 'Roadway Type')),
        roadwayConditions,
        weather,

        crashWith: normalizeCrashWith(getStr(raw, 'Crash With')),
        severity: normalizeSeverity(getStr(raw, 'Highest Injury Severity Alleged')),
        cpPreCrashMovement: getStr(raw, 'CP Pre-Crash Movement'),
        svPreCrashMovement: getStr(raw, 'SV Pre-Crash Movement'),
        svPrecrashSpeedMph: svSpeed,
        anyAirbagsDeployed: getStr(raw, 'Any Air Bags Deployed?'),
        anyVehicleTowed: getStr(raw, 'Was Any Vehicle Towed?'),
        passengersBelted: getStr(raw, 'Were All Passengers Belted?'),
        contactAreasCp,
        contactAreasSv,

        sources,
        dataAvailability,
        investigatingAgency: getStr(raw, 'Investigating Agency'),

        narrative: narrativeClamped.value,
        narrativeExcerpt: excerptClamped.value,
        narrativeIsTruncated: narrativeClamped.truncated,
      }

      return incident
    })

    for (const i of tmp) {
      const existing = incidentMap.get(i.id)
      if (!existing || i.reportVersion > existing.reportVersion) {
        incidentMap.set(i.id, i)
      }
    }

    return Array.from(incidentMap.values()).sort(
      (a, b) => (b.incidentDateISO || '').localeCompare(a.incidentDateISO || '') || b.reportVersion - a.reportVersion
    )
  }

  // Build output
  const processedTesla = processProvider('tesla', teslaRaw)
  const processedWaymo = processProvider('waymo', waymoRaw)

  // Build incidents lists
  const teslaIncidents = buildProviderIncidents('tesla', teslaRaw)
  let waymoIncidents = buildProviderIncidents('waymo', waymoRaw)

  // AI Fault Analysis for Waymo incidents
  let faultSummary: FaultSummary | undefined
  if (genai) {
    console.log('\n--- AI Fault Analysis ---')
    const faultResults = await analyzeAllWaymoIncidents(waymoIncidents)

    if (faultResults.size > 0) {
      // Attach fault analysis to each incident
      waymoIncidents = waymoIncidents.map(incident => {
        const faultAnalysis = faultResults.get(incident.id)
        return faultAnalysis ? { ...incident, faultAnalysis } : incident
      })

      // Generate summary
      faultSummary = generateFaultSummary(faultResults)
      console.log(`\nFault Analysis Summary:`)
      console.log(`  Total analyzed: ${faultSummary.totalAnalyzed}`)
      console.log(`  Other at fault: ${faultSummary.otherAtFault} (${faultSummary.otherAtFaultRate}%)`)
      console.log(`  Waymo at fault: ${faultSummary.waymoAtFault} (${faultSummary.waymoAtFaultRate}%)`)
      console.log(`  Unclear: ${faultSummary.unclear}`)
      console.log(`  Avg confidence: ${faultSummary.avgConfidence}%`)
    }
  } else {
    console.log('\nSkipping AI fault analysis: GEMINI_API_KEY not configured')
    if (fs.existsSync(summaryOutputPath)) {
      try {
        const existingSummary = JSON.parse(fs.readFileSync(summaryOutputPath, 'utf-8'))
        const existingFaultSummary = existingSummary?.providers?.waymo?.faultSummary
        if (existingFaultSummary) {
          faultSummary = existingFaultSummary
          console.log('Reusing existing Waymo fault summary from previous build')
        }
      } catch (error) {
        console.warn('Unable to reuse prior Waymo fault summary:', error instanceof Error ? error.message : error)
      }
    }
  }

  // Attach fault summary to Waymo provider data
  const processedWaymoWithFault: ProviderData = {
    ...processedWaymo,
    faultSummary,
  }

  const summary: SummaryOutput = {
    schema_version: 3,
    generated_at: new Date().toISOString(),
    source: 'NHTSA Standing General Order 2021-01 - ADS Incident Reports',
    source_url: 'https://www.nhtsa.gov/laws-regulations/standing-general-order-crash-reporting',
    providers: {
      tesla: processedTesla,
      waymo: processedWaymoWithFault,
    },
  }

  const incidents: IncidentsOutput = {
    schema_version: 3,
    generated_at: summary.generated_at,
    source: summary.source,
    source_url: summary.source_url,
    providers: {
      tesla: { incidents: teslaIncidents },
      waymo: { incidents: waymoIncidents },
    },
  }

  // Ensure output directory exists
  if (!fs.existsSync(outputDir)) {
    fs.mkdirSync(outputDir, { recursive: true })
    console.log(`Created directory: ${outputDir}`)
  }

  // Write outputs
  fs.writeFileSync(summaryOutputPath, JSON.stringify(summary, null, 2))
  fs.writeFileSync(incidentsOutputPath, JSON.stringify(incidents, null, 2))
  console.log(`\nWritten summary to: ${summaryOutputPath}`)
  console.log(`Written incidents to: ${incidentsOutputPath}`)
  console.log('\nSummary:')
  console.log(`  Tesla: ${summary.providers.tesla.kpis.total} incidents, ${summary.providers.tesla.kpis.adsEngagedRate}% ADS engaged`)
  console.log(`  Waymo: ${summary.providers.waymo.kpis.total} incidents, ${summary.providers.waymo.kpis.adsEngagedRate}% ADS engaged`)
}

main().catch(console.error)
