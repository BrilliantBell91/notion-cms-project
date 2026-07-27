import { describe, it, expect, vi } from "vitest"
import { withRetry, shouldTryNextModel } from "./geminiRetry"

vi.mock("@google/genai", () => {
  class ApiError extends Error {
    status: number
    constructor(options: { message: string; status: number }) {
      super(options.message)
      this.name = "ApiError"
      this.status = options.status
    }
  }
  return { ApiError }
})

describe("geminiRetry", () => {
  describe("withRetry", () => {
    it("일반 429(할당량 소진)는 재시도 끝에 성공하면 결과를 반환한다", async () => {
      vi.useFakeTimers()
      const { ApiError } = await import("@google/genai")
      const fn = vi
        .fn()
        .mockRejectedValueOnce(new ApiError({ message: "Too Many Requests", status: 429 }))
        .mockResolvedValueOnce("ok")

      const promise = withRetry(fn)
      await vi.runAllTimersAsync()
      const result = await promise

      expect(result).toBe("ok")
      expect(fn).toHaveBeenCalledTimes(2)
      vi.useRealTimers()
    })

    it('429 메시지에 "limit: 0"이 있으면 재시도 없이 즉시 에러를 던진다(영구 차단)', async () => {
      const { ApiError } = await import("@google/genai")
      const error = new ApiError({
        message:
          "Quota exceeded for metric: ..., limit: 0, model: gemini-2.5-flash-preview-image",
        status: 429,
      })
      const fn = vi.fn().mockRejectedValue(error)

      await expect(withRetry(fn)).rejects.toThrow(error)
      expect(fn).toHaveBeenCalledTimes(1)
    })

    it("재시도 대상이 아닌 예외는 즉시 던진다", async () => {
      const fn = vi.fn().mockRejectedValue(new Error("network error"))

      await expect(withRetry(fn)).rejects.toThrow("network error")
      expect(fn).toHaveBeenCalledTimes(1)
    })
  })

  describe("shouldTryNextModel", () => {
    it("429/404/503 ApiError면 true를 반환한다", async () => {
      const { ApiError } = await import("@google/genai")
      expect(shouldTryNextModel(new ApiError({ message: "x", status: 429 }))).toBe(true)
      expect(shouldTryNextModel(new ApiError({ message: "x", status: 404 }))).toBe(true)
      expect(shouldTryNextModel(new ApiError({ message: "x", status: 503 }))).toBe(true)
    })

    it("그 외 에러는 false를 반환한다", () => {
      expect(shouldTryNextModel(new Error("network error"))).toBe(false)
    })
  })
})
