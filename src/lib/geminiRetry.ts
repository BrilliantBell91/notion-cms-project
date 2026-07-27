// Gemini API 호출 공통 재시도 유틸. llm.ts(텍스트 생성)와 imageGen.ts(이미지 생성/검증)
// 양쪽에서 동일한 429/503 재시도 정책을 쓰기 위해 분리했다.

import { ApiError } from "@google/genai"
import { GEMINI_RATE_LIMIT } from "@/constants"

function sleep(ms: number) {
  return new Promise((resolve) => setTimeout(resolve, ms))
}

// "limit: 0"은 할당량을 다 써서 일시적으로 막힌 게 아니라, 이 계정에서 해당 모델이
// 무료 티어에서 애초에 완전히 비활성화되어 있다는 뜻이다(실측 확인:
// gemini-2.5-flash-preview-image). 재시도해도 절대 회복되지 않으므로, 지수 백오프로
// 기다리는 건 순수 낭비다 — 실측으로 이 하나 때문에 요청 1건이 97초까지 걸리고,
// 그 지연 동안 같은 요청 안의 다른 Gemini 호출(검증 등)까지 분당 호출 제한에 걸려
// 연쇄 실패하는 사고로 이어졌다.
function isPermanentlyZeroQuota(error: ApiError): boolean {
  return /limit:\s*0\b/.test(error.message)
}

// 429(rate limit)와 503(일시 과부하 - 실측 확인됨)은 같은 모델로 잠시 후
// 재시도하면 회복될 수 있어 지수 백오프로 재시도한다. 단, 위 "limit: 0"(영구 차단)은
// 재시도 대상에서 제외해 즉시 포기하고 폴백 경로로 넘어가게 한다.
export async function withRetry<T>(fn: () => Promise<T>): Promise<T> {
  let attempt = 0
  while (true) {
    try {
      return await fn()
    } catch (error) {
      const isTransient =
        error instanceof ApiError &&
        (error.status === 429 || error.status === 503) &&
        !isPermanentlyZeroQuota(error)
      if (!isTransient || attempt >= GEMINI_RATE_LIMIT.MAX_RETRIES) throw error
      await sleep(GEMINI_RATE_LIMIT.RETRY_BACKOFF_MS * 2 ** attempt)
      attempt++
    }
  }
}

// 재시도로도 해소되지 않는 429(할당량 소진), 404(이 계정에서 모델 미지원),
// 503(모델 일시 과부하 - 실측 확인됨)이면 다음 모델로 넘어간다(모델 폴백 체인이 있는 경우).
// 그 외 에러(응답에 text 없음, 504 등)는 즉시 전파한다.
export function shouldTryNextModel(error: unknown): boolean {
  return (
    error instanceof ApiError &&
    (error.status === 429 || error.status === 404 || error.status === 503)
  )
}
