// 순수 키워드 겹침(imageMatching.ts의 matchImagesMonotonicByStage)은 비전 캡션과 본문
// 단어가 그대로 겹칠 때만 맞는다. 캡션과 본문이 같은 대상을 다르게 표현하면(동의어
// 사전에 없는 표현 차이 등) 겹침이 0이 되어 위치 기반 폴백으로 넘어가버리는 사고가
// 실측 확인됐다(샐러드/계란찜/사시미/참치뱃살 위치 오류). 본문을 생성한 것과 같은
// 텍스트 LLM에게 문단 목록과 사진 캡션을 함께 보여주고 의미 기반 매핑을 요청하면
// 부분 문자열 일치보다 훨씬 정확하게 맞출 수 있다. 이 호출은 초안 생성당 1회만
// 발생하며(사진 장수와 무관), 실패하거나 응답이 코스 순서를 어기면 호출부가 전부
// 버리고 결정론적 폴백(matchImagesMonotonicByStage)을 쓰도록 null을 반환한다.

import { GoogleGenAI } from "@google/genai"
import { withRetry, shouldTryNextModel } from "./geminiRetry"
import { generateGroqText } from "./groqClient"

const TIMEOUT_MS = 30_000

// llm.ts의 MODEL_FALLBACK_CHAIN과 값은 같지만, llm.ts가 이 파일을 import하므로
// 순환 import를 피하기 위해 이 파일 전용으로 별도 정의한다.
const MATCH_MODEL_FALLBACK_CHAIN = [
  "gemini-3-flash-preview",
  "gemini-3.1-flash-lite",
  "gemini-2.0-flash",
  "gemini-flash-latest",
] as const

export interface MatchableImage {
  caption: string
  courseStage: number
}

export interface MatchableParagraph {
  index: number
  text: string
}

const STAGE_LABELS: Record<number, string> = {
  0: "전채",
  1: "회",
  2: "초밥",
  3: "요리",
  4: "디저트",
}

function buildPrompt(
  images: MatchableImage[],
  paragraphs: MatchableParagraph[],
  instructions?: string
): string {
  const imageLines = images
    .map((img, i) => {
      const stageLabel = img.courseStage in STAGE_LABELS ? STAGE_LABELS[img.courseStage] : "알수없음"
      return `I${i + 1}) ${img.caption || "(설명 없음)"} [코스단계: ${stageLabel}]`
    })
    .join("\n")
  const paragraphLines = paragraphs.map((p, i) => `P${i + 1}) ${p.text.slice(0, 120)}`).join("\n")
  const instructionsText = instructions?.trim()
    ? `\n사용자 지정 배치 요구사항 (있으면 아래 일반 규칙보다 우선 참고): ${instructions.trim()}\n`
    : ""

  return `아래는 블로그 글의 문단 목록과, 그 글에 첨부할 사진들의 설명(캡션)입니다.

문단 목록:
${paragraphLines}

사진 목록:
${imageLines}

각 사진(I1~I${images.length})을 내용상 가장 어울리는 문단 번호(P1~P${paragraphs.length})에 배정하세요. 사진은 배정된 문단 바로 위에 표시됩니다(사진 → 그 사진을 설명하는 문단 순서) — 그 사진의 내용을 실제로 언급/묘사하는 문단을 고르세요.
${instructionsText}규칙:
1. 사진 설명과 문단 내용이 실제로 일치해야 합니다(예: "샐러드" 사진은 샐러드를 언급하는 문단에 배정). 문서 안에서 사진이나 문단이 나온 순서는 신경 쓰지 마세요 — 내용이 맞으면 순서와 상관없이 배정하세요.
2. 사진은 가급적 서로 다른 문단에 1장씩 배정하세요. 내용상 같은 문단에 몰릴 수밖에 없어도 한 문단에 3장 이상 배정하지 마세요.
3. 다른 설명 없이 아래 형식의 JSON 배열만 출력하세요: [{"image":1,"paragraph":3},{"image":2,"paragraph":3}]`
}

interface MatchResponseEntry {
  image: number
  paragraph: number
}

function isMatchResponseEntry(value: unknown): value is MatchResponseEntry {
  return (
    typeof value === "object" &&
    value !== null &&
    typeof (value as Record<string, unknown>).image === "number" &&
    typeof (value as Record<string, unknown>).paragraph === "number"
  )
}

// 응답에 코드펜스나 설명 텍스트가 섞여도 첫 JSON 배열만 추출해 파싱한다. 파싱에
// 실패하거나 형식이 어긋난 항목은 조용히 건너뛴다(전체 응답을 버리지 않음 — 일부라도
// 건질 수 있으면 건진다. 나머지는 호출부가 폴백으로 채운다).
function parseMatchResponse(
  text: string,
  imageCount: number,
  paragraphCount: number
): (number | null)[] {
  const results: (number | null)[] = Array.from({ length: imageCount }, () => null)
  const jsonMatch = text.match(/\[[\s\S]*\]/)
  if (!jsonMatch) return results

  let parsed: unknown
  try {
    parsed = JSON.parse(jsonMatch[0])
  } catch {
    return results
  }
  if (!Array.isArray(parsed)) return results

  for (const entry of parsed) {
    if (!isMatchResponseEntry(entry)) continue
    const imageIndex = entry.image - 1
    const paragraphIndex = entry.paragraph - 1
    if (imageIndex < 0 || imageIndex >= imageCount) continue
    if (paragraphIndex < 0 || paragraphIndex >= paragraphCount) continue
    results[imageIndex] = paragraphIndex
  }
  return results
}

async function callMatchModel(apiKey: string, prompt: string): Promise<string | null> {
  const ai = new GoogleGenAI({ apiKey })
  for (const model of MATCH_MODEL_FALLBACK_CHAIN) {
    try {
      const response = await withRetry(() =>
        ai.models.generateContent({
          model,
          contents: prompt,
          config: { httpOptions: { timeout: TIMEOUT_MS } },
        })
      )
      return response.text ?? null
    } catch (error) {
      if (!shouldTryNextModel(error)) return null
      console.warn(`[imageMatchLlm] ${model} 사용 불가(할당량 소진/미지원) — 다음 모델로 전환`, error)
    }
  }
  return null
}

/**
 * 문단 목록과 사진 캡션을 LLM에게 함께 보여주고 의미 기반 매핑을 요청한다. 이미지
 * 인덱스 기준(images와 같은 순서)으로 candidateParagraphs 안의 "실제 문단 인덱스"를
 * 반환한다. 호출/파싱이 전부 실패하면(응답 없음) null을 반환해 호출부가 결정론적
 * 폴백을 쓰도록 한다.
 */
export async function matchImagesToParagraphsViaLlm(
  apiKey: string,
  images: MatchableImage[],
  candidateParagraphs: MatchableParagraph[],
  instructions?: string
): Promise<(number | null)[] | null> {
  if (images.length === 0 || candidateParagraphs.length === 0) return null

  const prompt = buildPrompt(images, candidateParagraphs, instructions)

  let responseText: string | null = null
  try {
    responseText = await callMatchModel(apiKey, prompt)
  } catch (error) {
    console.warn("[imageMatchLlm] 매칭 호출 실패", error)
  }
  if (!responseText) {
    responseText = await generateGroqText("", prompt)
  }
  if (!responseText) return null

  const localIndexes = parseMatchResponse(responseText, images.length, candidateParagraphs.length)
  if (localIndexes.every((v) => v === null)) return null

  return localIndexes.map((localIndex) =>
    localIndex === null ? null : candidateParagraphs[localIndex].index
  )
}

function buildExtractRequestedImagePrompt(instructions: string): string {
  return `아래는 블로그 글 작성 시 사용자가 남긴 특별 요구사항입니다.

요구사항: "${instructions}"

이 요구사항이 "본문에 없는 새로운 이미지를 추가/생성해달라"는 내용을 포함하는지 판단하세요.
- 포함하지 않는다면(문체, 내용 강조, 기존 사진의 배치·순서 등 다른 종류의 요청이면) 정확히 "NONE"이라고만 답하세요.
- 포함한다면, 다른 설명 없이 아래 3줄 형식 그대로만 답하세요:
MODE: SEARCH 또는 GENERATE
CATEGORY: MENU 또는 EXTERIOR 또는 INTERIOR 또는 GENERIC
BRIEF: 이미지 생성 AI에게 그대로 전달할 수 있는 한 문장 장면 묘사

MODE 판단 기준:
- 사용자가 "웹 검색", "실제 사진", "진짜 사진"처럼 실사(그림/일러스트가 아닌 진짜 촬영된 사진)를 원한다는 뜻을 밝히면 SEARCH.
- 그 외(그려줘, 만들어줘, 일러스트로, 또는 실사/생성 여부를 특별히 밝히지 않음)는 GENERATE.

CATEGORY 판단 기준:
- 가게/식당의 메뉴판, 메뉴 사진을 요청하면 MENU.
- 가게 외관, 간판을 요청하면 EXTERIOR.
- 가게 내부, 인테리어를 요청하면 INTERIOR.
- 그 외(음식 자체, 인포그래픽, 특정 장면 등)는 GENERIC.`
}

export interface RequestedImageBrief {
  /** 이미지 생성 AI에게 그대로 전달할 수 있는 한 문장 장면 묘사(검색 모드에서는 참고용) */
  brief: string
  /** SEARCH: 실제 웹 검색으로 실사 이미지를 찾음. GENERATE: AI가 이미지를 새로 생성함 */
  mode: "search" | "generate"
  /** 검색 모드에서 어떤 검증된 검색 함수를 재사용할지 결정하는 분류 */
  category: "menu" | "exterior" | "interior" | "generic"
}

function parseRequestedImageResponse(responseText: string): RequestedImageBrief | null {
  const cleaned = responseText.trim()
  if (!cleaned || /^NONE\b/i.test(cleaned)) return null

  const modeMatch = cleaned.match(/MODE:\s*(SEARCH|GENERATE)/i)
  const categoryMatch = cleaned.match(/CATEGORY:\s*(MENU|EXTERIOR|INTERIOR|GENERIC)/i)
  const briefMatch = cleaned.match(/BRIEF:\s*(.+)/i)

  // 형식이 깨지면(모델이 지시를 안 따름) 새 필드 없이 예전처럼 GENERATE로 안전하게
  // 폴백한다 — 이미지 요청 자체는 인식됐으니 최소한 AI 생성 경로는 그대로 살린다.
  if (!briefMatch) return null

  const mode = modeMatch && /SEARCH/i.test(modeMatch[1]) ? "search" : "generate"
  const category = categoryMatch
    ? (categoryMatch[1].toLowerCase() as RequestedImageBrief["category"])
    : "generic"

  return { brief: briefMatch[1].trim().slice(0, 200), mode, category }
}

/**
 * post.aiInstructions(Notion "AI Requirements" 속성)가 "본문에 없는 새 이미지를
 * 추가해달라"는 요청을 포함하는지 판단하고, 포함하면 어떤 방식(실사 검색 vs AI
 * 생성)과 카테고리(메뉴판/외관/내부/기타)로 처리해야 하는지까지 함께 반환한다.
 * 그런 요청이 없거나(문체/배치 등 다른 종류) 판별 자체가 실패하면 null을 반환해
 * 호출부가 기존 파이프라인을 그대로 유지하도록 한다.
 */
export async function extractRequestedImageBrief(
  apiKey: string,
  instructions: string
): Promise<RequestedImageBrief | null> {
  const trimmed = instructions.trim()
  if (!trimmed) return null

  const prompt = buildExtractRequestedImagePrompt(trimmed)
  let responseText: string | null = null
  try {
    responseText = await callMatchModel(apiKey, prompt)
  } catch (error) {
    console.warn("[imageMatchLlm] 요청 이미지 추출 호출 실패", error)
  }
  if (!responseText) {
    responseText = await generateGroqText("", prompt)
  }
  if (!responseText) return null

  return parseRequestedImageResponse(responseText)
}

// LLM 응답이 실제로 코스 순서를 지켰는지 검증한다. courseStage가 있는(UNKNOWN이 아닌)
// 사진만 대상으로, 단계별로 배정된 문단 인덱스 구간이 코스 순서와 함께 겹치지 않고
// 증가하는지 확인한다 — 어기면(예: 초밥이 사시미보다 앞에 배정) 호출부가 이 응답
// 전체를 버리고 결정론적 폴백(matchImagesMonotonicByStage)을 쓸 수 있도록 false를 반환한다.
export function respectsCourseOrder(
  images: MatchableImage[],
  assignedParagraphIndexes: (number | null)[]
): boolean {
  const byStage = new Map<number, number[]>()
  images.forEach((image, i) => {
    const paragraphIndex = assignedParagraphIndexes[i]
    if (paragraphIndex === null || image.courseStage < 0) return
    const list = byStage.get(image.courseStage) ?? []
    list.push(paragraphIndex)
    byStage.set(image.courseStage, list)
  })

  const stages = [...byStage.keys()].sort((a, b) => a - b)
  for (let i = 1; i < stages.length; i++) {
    const prevMax = Math.max(...byStage.get(stages[i - 1])!)
    const currMin = Math.min(...byStage.get(stages[i])!)
    if (currMin < prevMax) return false
  }
  return true
}
