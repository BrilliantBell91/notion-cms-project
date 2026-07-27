import { describe, it, expect, vi, beforeEach } from "vitest"
import { inferFacilityFromReviews, inferMenuPricesFromReviews } from "./naverReviewSearch"

const generateContentMock = vi.fn()
const fetchMock = vi.fn()

vi.stubGlobal("fetch", fetchMock)

vi.mock("@google/genai", () => ({
  GoogleGenAI: vi.fn(() => ({
    models: { generateContent: generateContentMock },
  })),
}))

vi.mock("./geminiRetry", () => ({
  shouldTryNextModel: () => false,
}))

describe("naverReviewSearch", () => {
  beforeEach(() => {
    generateContentMock.mockReset()
    fetchMock.mockReset()
    process.env.NAVER_SEARCH_CLIENT_ID = "test-client-id"
    process.env.NAVER_SEARCH_CLIENT_SECRET = "test-client-secret"
  })

  describe("inferMenuPricesFromReviews", () => {
    it("리뷰 스니펫에 메뉴명+가격이 있으면 그대로 반환한다", async () => {
      fetchMock.mockResolvedValueOnce({
        ok: true,
        json: async () => ({
          items: [{ title: "맛집 후기", description: "아메리카노는 4500원, 라떼는 5000원이었다" }],
        }),
      })
      generateContentMock.mockResolvedValueOnce({ text: "아메리카노 4500원\n라떼 5000원" })

      const result = await inferMenuPricesFromReviews("test-key", "테스트카페")

      expect(result).toBe("아메리카노 4500원\n라떼 5000원")
    })

    it("리뷰에 가격 언급이 없으면(정보없음) null을 반환하고 지어내지 않는다", async () => {
      fetchMock.mockResolvedValueOnce({
        ok: true,
        json: async () => ({ items: [{ title: "맛집 후기", description: "분위기가 좋았다" }] }),
      })
      generateContentMock.mockResolvedValueOnce({ text: "정보없음" })

      const result = await inferMenuPricesFromReviews("test-key", "테스트카페")

      expect(result).toBeNull()
    })

    it("블로그 검색 결과가 아예 없으면 LLM 호출 없이 null을 반환한다", async () => {
      fetchMock.mockResolvedValueOnce({ ok: true, json: async () => ({ items: [] }) })

      const result = await inferMenuPricesFromReviews("test-key", "테스트카페")

      expect(result).toBeNull()
      expect(generateContentMock).not.toHaveBeenCalled()
    })

    it("네이버 검색 API 키가 없으면 null을 반환한다", async () => {
      delete process.env.NAVER_SEARCH_CLIENT_ID
      delete process.env.NAVER_SEARCH_CLIENT_SECRET

      const result = await inferMenuPricesFromReviews("test-key", "테스트카페")

      expect(result).toBeNull()
      expect(fetchMock).not.toHaveBeenCalled()
    })
  })

  describe("inferFacilityFromReviews (회귀 확인)", () => {
    it("기존 편의시설 추론 동작은 그대로 유지된다", async () => {
      fetchMock.mockResolvedValueOnce({
        ok: true,
        json: async () => ({ items: [{ title: "후기", description: "화장실은 내부에 있음" }] }),
      })
      generateContentMock.mockResolvedValueOnce({ text: "있음, 내부 위치" })

      const result = await inferFacilityFromReviews("test-key", "테스트카페", "화장실")

      expect(result).toBe("있음, 내부 위치")
    })
  })
})
