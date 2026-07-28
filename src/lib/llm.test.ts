import { describe, it, expect, vi, beforeEach } from "vitest"
import { generateNaverDraft, MODEL_FALLBACK_CHAIN, redistributeForDensity, buildImageAnchorMap } from "./llm"
import type { Post, NotionBlock } from "@/types"

const generateContentMock = vi.fn()
const {
  searchRealImagesMock,
  searchGoogleImagesMock,
  verifyImageRelevanceMock,
  searchNaverPlaceMock,
  fetchNaverPlaceDetailMock,
  fetchNaverPlacePhotosMock,
  fetchNaverPlaceAiCategoryPhotosMock,
  inferFacilityFromReviewsMock,
  inferMenuPricesFromReviewsMock,
  fetchMock,
  generateGroqTextMock,
  generateGroqVisionTextMock,
} = vi.hoisted(() => ({
  searchRealImagesMock: vi.fn().mockResolvedValue([]),
  searchGoogleImagesMock: vi.fn().mockResolvedValue([]),
  verifyImageRelevanceMock: vi.fn().mockResolvedValue("relevant"),
  searchNaverPlaceMock: vi.fn().mockResolvedValue(null),
  fetchNaverPlaceDetailMock: vi.fn().mockResolvedValue(null),
  fetchNaverPlacePhotosMock: vi.fn().mockResolvedValue([]),
  // 이 파일은 findExteriorImageViaSearch/findMenuImageViaSearch(thumbnail.ts)를 실제
  // 구현 그대로 거치는데, 그 안에서 네이버 AI 분류 사진(fetchNaverPlaceAiCategoryPhotos)을
  // 최우선으로 조회한다. 목킹하지 않으면 실제 구현이 전역 fetch 스텁을 그대로 호출해,
  // 이 파일 곳곳의 fetchMock.mockResolvedValueOnce 순서(이미지 다운로드 검증용)를
  // 예기치 않게 하나씩 밀어버리는 사고로 이어진다 — 기본값 빈 배열로 완전히 격리한다.
  fetchNaverPlaceAiCategoryPhotosMock: vi.fn().mockResolvedValue([]),
  inferFacilityFromReviewsMock: vi.fn().mockResolvedValue(null),
  inferMenuPricesFromReviewsMock: vi.fn().mockResolvedValue(null),
  // verifyImageRelevanceMock이 실제 구현을 대체하므로 원래는 fetch가 호출될 일이 없지만,
  // 혹시 놓친 경로가 실제 네트워크를 타지 않도록 안전망으로 항상 실패시켜둔다.
  fetchMock: vi.fn().mockResolvedValue({ ok: false }),
  // 기본값 null: Gemini 체인이 전부 실패해도 Groq 키가 없으면(기본 상태) 기존과 동일하게
  // lastError를 던져야 하므로, 명시적으로 mockResolvedValueOnce하지 않는 한 항상 null.
  generateGroqTextMock: vi.fn().mockResolvedValue(null),
  // analyzeImagesBatch(imageMatching.ts)가 내부적으로 runVisionPromptBatch/callVisionModel
  // (imageGen.ts)을 실제 구현 그대로 거치므로, 그 경로가 Gemini 소진 후 시도하는
  // generateGroqVisionText도 이 파일에서 함께 목킹해야 한다 — 안 하면 imageGen.ts가 가져오는
  // 값이 undefined가 되어 "generateGroqVisionText is not a function"으로 터진다.
  generateGroqVisionTextMock: vi.fn().mockResolvedValue(null),
}))

vi.stubGlobal("fetch", fetchMock)

vi.mock("./imageSearch", () => ({
  searchRealImages: searchRealImagesMock,
  searchGoogleImages: searchGoogleImagesMock,
}))

vi.mock("./naverLocalSearch", () => ({
  searchNaverPlace: searchNaverPlaceMock,
}))

vi.mock("./naverReviewSearch", () => ({
  inferFacilityFromReviews: inferFacilityFromReviewsMock,
  inferMenuPricesFromReviews: inferMenuPricesFromReviewsMock,
}))

vi.mock("./groqClient", () => ({
  generateGroqText: generateGroqTextMock,
  generateGroqVisionText: generateGroqVisionTextMock,
}))

// extractNaverPlaceId는 실제 구현(순수 정규식 파싱)을 그대로 쓰고, fetchNaverPlaceDetail/
// fetchNaverPlacePhotos(둘 다 실제 네트워크 호출)만 목으로 제어한다.
vi.mock("./naverPlaceDetail", async (importOriginal) => {
  const actual = await importOriginal<typeof import("./naverPlaceDetail")>()
  return {
    ...actual,
    fetchNaverPlaceDetail: fetchNaverPlaceDetailMock,
    fetchNaverPlacePhotos: fetchNaverPlacePhotosMock,
    fetchNaverPlaceAiCategoryPhotos: fetchNaverPlaceAiCategoryPhotosMock,
  }
})

// generateIllustrativeImage는 실제 구현(아래 "@google/genai" 목 기반)을 그대로 쓰고,
// verifyImageRelevance만 별도로 제어한다(비전 검증 호출까지 실제로 흉내내면 테스트가
// 지나치게 복잡해지므로).
vi.mock("./imageGen", async (importOriginal) => {
  const actual = await importOriginal<typeof import("./imageGen")>()
  return {
    ...actual,
    verifyImageRelevance: verifyImageRelevanceMock,
  }
})

vi.mock("@google/genai", () => {
  class ApiError extends Error {
    status: number
    constructor(options: { message: string; status: number }) {
      super(options.message)
      this.name = "ApiError"
      this.status = options.status
    }
  }
  return {
    GoogleGenAI: vi.fn(() => ({
      models: { generateContent: generateContentMock },
    })),
    ApiError,
    UrlRetrievalStatus: {
      URL_RETRIEVAL_STATUS_UNSPECIFIED: "URL_RETRIEVAL_STATUS_UNSPECIFIED",
      URL_RETRIEVAL_STATUS_SUCCESS: "URL_RETRIEVAL_STATUS_SUCCESS",
      URL_RETRIEVAL_STATUS_ERROR: "URL_RETRIEVAL_STATUS_ERROR",
      URL_RETRIEVAL_STATUS_PAYWALL: "URL_RETRIEVAL_STATUS_PAYWALL",
      URL_RETRIEVAL_STATUS_UNSAFE: "URL_RETRIEVAL_STATUS_UNSAFE",
    },
  }
})

describe("llm", () => {
  const mockPost: Post = {
    id: "test-id",
    notionId: "notion-id",
    title: "테스트 포스트",
    content: "테스트 본문",
    excerpt: "테스트 요약",
    category: "맛집",
    tags: ["서울", "카페"],
    imageUrl: "https://example.com/image.jpg",
    status: "발행됨",
    publishedAt: new Date("2026-07-11"),
    naverDraftStatus: "미생성",
    naverPostUrl: undefined,
    blocks: [],
    thumbnailBlockId: undefined,
    createdAt: new Date(),
    updatedAt: new Date(),
  }

  beforeEach(() => {
    // clearAllMocks는 호출 기록만 정리하고 구현(mockResolvedValue 등)은 남겨서, 어떤
    // 테스트가 persistent(non-once)로 설정한 동작이 다음 테스트로 새는 문제가 있었다.
    // (예: GoogleGenAI 생성자 목처럼 계속 살아있어야 하는 것도 있어 vi.resetAllMocks()는
    // 쓸 수 없으므로, 문제가 됐던 3개 목만 개별적으로 mockReset한다)
    vi.clearAllMocks()
    delete process.env.LLM_API_KEY
    generateContentMock.mockReset()
    searchRealImagesMock.mockReset().mockResolvedValue([])
    verifyImageRelevanceMock.mockReset().mockResolvedValue("relevant")
    searchNaverPlaceMock.mockReset().mockResolvedValue(null)
    fetchNaverPlaceDetailMock.mockReset().mockResolvedValue(null)
    fetchNaverPlacePhotosMock.mockReset().mockResolvedValue([])
    fetchNaverPlaceAiCategoryPhotosMock.mockReset().mockResolvedValue([])
    inferFacilityFromReviewsMock.mockReset().mockResolvedValue(null)
    inferMenuPricesFromReviewsMock.mockReset().mockResolvedValue(null)
    fetchMock.mockReset().mockResolvedValue({ ok: false })
    generateGroqTextMock.mockReset().mockResolvedValue(null)
    generateGroqVisionTextMock.mockReset().mockResolvedValue(null)
  })

  describe("generateNaverDraft", () => {
    it("LLM_API_KEY가 없으면 에러를 던진다", async () => {
      await expect(generateNaverDraft(mockPost)).rejects.toThrow(
        "LLM_API_KEY가 설정되지 않았습니다."
      )
      expect(generateContentMock).not.toHaveBeenCalled()
    })

    it("정상 응답 시 생성된 텍스트를 반환한다", async () => {
      process.env.LLM_API_KEY = "test-key"
      generateContentMock.mockResolvedValueOnce({ text: "생성된 초안 내용" })

      const { content: result } = await generateNaverDraft(mockPost)

      expect(result).toBe("생성된 초안 내용")
      expect(generateContentMock).toHaveBeenCalledTimes(1)
    })

    it("tags가 있으면 필수 포함 해시태그로 사용자 메시지에 들어간다", async () => {
      process.env.LLM_API_KEY = "test-key"
      generateContentMock.mockResolvedValueOnce({ text: "생성된 초안 내용" })

      await generateNaverDraft(mockPost)

      const callArgs = generateContentMock.mock.calls[0][0]
      expect(callArgs.contents).toContain("필수 포함 해시태그: 서울, 카페")
    })

    it("tags가 없으면 스타일에 맞게 직접 구성하라는 안내가 들어간다", async () => {
      process.env.LLM_API_KEY = "test-key"
      generateContentMock.mockResolvedValueOnce({ text: "생성된 초안 내용" })

      await generateNaverDraft({ ...mockPost, tags: [] })

      const callArgs = generateContentMock.mock.calls[0][0]
      expect(callArgs.contents).toContain("필수 포함 해시태그: (입력 없음")
    })

    it("keywords가 있으면 필수 포함 문구가 사용자 메시지에 들어간다", async () => {
      process.env.LLM_API_KEY = "test-key"
      generateContentMock.mockResolvedValueOnce({ text: "생성된 초안 내용" })

      await generateNaverDraft({ ...mockPost, keywords: ["숙성회", "오션뷰"] })

      const callArgs = generateContentMock.mock.calls[0][0]
      expect(callArgs.contents).toContain("필수 포함 키워드")
      expect(callArgs.contents).toContain("숙성회, 오션뷰")
    })

    it("aiInstructions(Notion 'AI Requirements' 속성)가 있으면 최우선 지시로 사용자 메시지에 들어간다", async () => {
      process.env.LLM_API_KEY = "test-key"
      generateContentMock.mockResolvedValueOnce({ text: "생성된 초안 내용" })

      await generateNaverDraft({ ...mockPost, aiInstructions: "디저트 사진을 가장 먼저 언급해줘" })

      const callArgs = generateContentMock.mock.calls[0][0]
      expect(callArgs.contents).toContain("이번 글 전용 요구사항")
      expect(callArgs.contents).toContain("디저트 사진을 가장 먼저 언급해줘")
    })

    it("aiInstructions가 새 이미지 추가를 요청하면 AI로 생성해 본문에 삽입한다 (allowAiFallback=false 카테고리에서도 반영)", async () => {
      process.env.LLM_API_KEY = "test-key"
      generateContentMock
        .mockResolvedValueOnce({
          text: "안녕하세요.\n\n용돈을 받아서 정말 기뻤던 하루였습니다 아이가 활짝 웃었어요.\n\n마무리 인사.",
        })
        .mockResolvedValueOnce({
          text: "MODE: GENERATE\nCATEGORY: GENERIC\nBRIEF: 엄마가 아이 지갑에 용돈을 넣어주는 모습",
        }) // extractRequestedImageBrief
        .mockResolvedValueOnce({
          candidates: [
            { content: { parts: [{ inlineData: { data: "REQIMG", mimeType: "image/png" } }] } },
          ],
        }) // generateIllustrativeImage

      // category 기본값(맛집)은 allowAiFallback=false — 그래도 명시적 요청 이미지는 반영돼야 한다.
      const { content: result } = await generateNaverDraft({
        ...mockPost,
        aiInstructions: "엄마가 아이 지갑에 돈을 넣어주는 이미지 추가해줘",
      })

      expect(result).toContain("data:image/png;base64,REQIMG")
      expect(generateContentMock.mock.calls[1][0].contents).toContain(
        "엄마가 아이 지갑에 돈을 넣어주는 이미지 추가해줘"
      )
      // 명시적으로 요청한 이미지는 인물 배제 지시 대신 완화된(일러스트 인물 허용) 지시를 받아야
      // "이미지는 붙었는데 내용이 요청과 다름" 문제가 재발하지 않는다.
      const imageGenPrompt = generateContentMock.mock.calls[2][0].contents
      expect(imageGenPrompt).toContain("요청받은 장면을 최대한 충실하게 표현하세요")
      expect(imageGenPrompt).not.toContain("인물 클로즈업이나 얼굴이 크게 나오는 초상 사진은 만들지 말고")
    })

    it("요청 이미지는 부족분 채움(2회)보다 많은 4회까지 시도해, 3번째 시도에서 성공해도 반영된다", async () => {
      process.env.LLM_API_KEY = "test-key"
      generateContentMock
        .mockResolvedValueOnce({
          text: "안녕하세요.\n\n용돈을 받아서 정말 기뻤던 하루였습니다 아이가 활짝 웃었어요.\n\n마무리 인사.",
        })
        .mockResolvedValueOnce({
          text: "MODE: GENERATE\nCATEGORY: GENERIC\nBRIEF: 엄마가 아이 지갑에 용돈을 넣어주는 모습",
        }) // extractRequestedImageBrief
        // 1차 시도: Gemini 이미지 파트 없음 → generateAiImage가 null 반환(Pollinations도
        // 아래 fetchMock이 실패로 응답해 최종 null)
        .mockResolvedValueOnce({ candidates: [{ content: { parts: [] } }] })
        // 2차 시도: 동일하게 실패
        .mockResolvedValueOnce({ candidates: [{ content: { parts: [] } }] })
        // 3차 시도: 역시 Gemini는 실패하지만 Pollinations가 성공해 검증까지 감
        .mockResolvedValueOnce({ candidates: [{ content: { parts: [] } }] })
        .mockResolvedValueOnce({ text: "예" }) // verifyImageRelevance

      fetchMock
        .mockResolvedValueOnce({ ok: false }) // 1차: Pollinations 이미지 확인 실패
        .mockResolvedValueOnce({ ok: false }) // 2차: Pollinations 이미지 확인 실패
        .mockResolvedValueOnce({
          ok: true,
          headers: { get: () => "image/jpeg" },
        }) // 3차: Pollinations 이미지 확인 성공
        .mockResolvedValueOnce({
          ok: true,
          headers: { get: () => "image/jpeg" },
          arrayBuffer: async () => new ArrayBuffer(4),
        }) // verifyImageRelevance의 다운로드

      const { content: result } = await generateNaverDraft({
        ...mockPost,
        aiInstructions: "엄마가 아이 지갑에 돈을 넣어주는 이미지 추가해줘",
      })

      expect(result).toMatch(/https:\/\/image\.pollinations\.ai\/prompt\//)
    })

    it("aiInstructions가 '웹 검색으로 메뉴판 사진 추가'를 요청하면 AI 생성 대신 실제 검색 이미지를 메뉴판 자리에 채택한다", async () => {
      process.env.LLM_API_KEY = "test-key"
      searchRealImagesMock.mockImplementation(async (query: string) =>
        query.includes("메뉴판") ? ["https://search.example.com/menu.jpg"] : []
      )
      fetchMock.mockResolvedValue({
        ok: true,
        headers: { get: () => "image/jpeg" },
        arrayBuffer: async () => new ArrayBuffer(4),
      })
      generateContentMock
        .mockResolvedValueOnce({
          text: "안녕하세요.\n\n첫 번째 이야기입니다 여기에는 사진이 들어갈 만큼 충분히 긴 본문 내용이 있습니다.\n\n마무리 인사.",
        })
        .mockResolvedValueOnce({
          text: "MODE: SEARCH\nCATEGORY: MENU\nBRIEF: 가게 메뉴판 사진",
        }) // extractRequestedImageBrief
        .mockResolvedValue({ text: "예" }) // 검색 후보 관련성 검증(비전) - 이후 모든 호출 공용

      // 이 글은 첨부 사진이 하나도 없어 STEP 2(attachments.length > 0 조건)만으로는
      // findMenuImageViaSearch가 트리거되지 않는 케이스다 — aiInstructions가 그 조건과
      // 무관하게 실사 검색을 직접 트리거할 수 있어야 한다는 것을 검증한다.
      const { content: result } = await generateNaverDraft({
        ...mockPost,
        aiInstructions: "음식 메뉴판 사진 웹 검색을 통해 추가해줘",
      })

      expect(searchRealImagesMock).toHaveBeenCalledWith("테스트 포스트 메뉴판", 5)
      expect(result).toContain(
        "[사진 원본 - 위치 유지, 절대 수정/삭제/설명 창작 금지: https://search.example.com/menu.jpg]"
      )
    })

    it("웹 검색 요청이 왔지만 검색으로 이미지를 못 찾으면 AI 생성으로 폴백한다", async () => {
      process.env.LLM_API_KEY = "test-key"
      // searchRealImagesMock/searchGoogleImagesMock 기본값(빈 배열)을 그대로 둬 검색이
      // 후보를 하나도 못 찾는 상황을 재현한다.
      generateContentMock
        .mockResolvedValueOnce({
          text: "안녕하세요.\n\n첫 번째 이야기입니다 여기에는 사진이 들어갈 만큼 충분히 긴 본문 내용이 있습니다.\n\n마무리 인사.",
        })
        .mockResolvedValueOnce({
          text: "MODE: SEARCH\nCATEGORY: MENU\nBRIEF: 가게 메뉴판 사진",
        }) // extractRequestedImageBrief
        .mockResolvedValueOnce({
          candidates: [
            { content: { parts: [{ inlineData: { data: "MENUIMG", mimeType: "image/png" } }] } },
          ],
        }) // 검색 실패 후 폴백한 generateIllustrativeImage

      const { content: result } = await generateNaverDraft({
        ...mockPost,
        aiInstructions: "음식 메뉴판 사진 웹 검색을 통해 추가해줘",
      })

      expect(result).toContain("data:image/png;base64,MENUIMG")
    })

    it("첨부 사진 하나가 라벨상 메뉴판과 매장내부로 동시에 분류돼도, 두 슬롯에 중복 삽입되지 않는다 (회귀 테스트)", async () => {
      // 실측 확인된 사고: 라벨/비전 분류가 한 사진에 isMenu와 isInterior를 동시에
      // true로 매길 수 있는데, 메뉴판/매장내부 슬롯이 각자 독립적으로
      // analyses.findIndex(a => a.isMenu) / (a => a.isInterior)를 계산해 같은 사진을
      // 두 슬롯 모두에 중복 삽입했다("메뉴판 ▼"와 "매장 내부 ▼" 양쪽에 같은 사진).
      process.env.LLM_API_KEY = "test-key"
      generateContentMock.mockResolvedValueOnce({
        text: "안녕하세요.\n\n메뉴판 ▼\n\n다양한 메뉴가 알차게 구성되어 있었다.\n\n매장 내부 ▼\n\n분위기가 아늑하고 좋았다 조명도 은은해서 마음에 들었음.\n\n마무리 인사.",
      })

      const { content: result } = await generateNaverDraft({
        ...mockPost,
        contentAttachments: [
          { kind: "image", url: "https://s3.example.com/menu-interior.jpg", label: "메뉴판 겸 내부 사진" },
        ],
      })

      const occurrences = result.split("https://s3.example.com/menu-interior.jpg").length - 1
      expect(occurrences).toBe(1)
    })

    it("aiInstructions로 실사 메뉴판 검색을 요청하면, 이미 메뉴판으로 분류된 기존 첨부 사진이 있어도 새로 찾은 사진이 메뉴판 자리를 차지하고 기존 사진은 사라지지 않는다 (회귀 테스트)", async () => {
      // 실측 확인된 사고: 첨부 사진 중 하나가 이미 메뉴판으로 분류돼 있으면
      // menuFromAttachmentIndex가 그 사진을 먼저 집어가, aiInstructions로 새로 요청한
      // 웹 검색 메뉴판 사진이 "메뉴판 ▼" 자리를 차지하지 못하고 일반 매칭 풀로 새어
      // 들어가 매장 내부 등 엉뚱한 문단 옆에 붙었다. 명시적 요청은 기존 분류보다
      // 우선해야 하고, 그렇다고 기존 첨부 사진이 통째로 누락돼서도 안 된다.
      process.env.LLM_API_KEY = "test-key"
      searchRealImagesMock.mockImplementation(async (query: string) =>
        query.includes("메뉴판") ? ["https://search.example.com/real-menu.jpg"] : []
      )
      fetchMock.mockResolvedValue({
        ok: true,
        headers: { get: () => "image/jpeg" },
        arrayBuffer: async () => new ArrayBuffer(4),
      })
      generateContentMock
        .mockResolvedValueOnce({
          text: "안녕하세요.\n\n메뉴판 ▼\n\n다양한 메뉴가 있었다 아주 훌륭한 구성이었다.\n\n첫 번째 이야기입니다 여기에는 사진이 들어갈 만큼 충분히 긴 본문 내용이 있습니다.\n\n마무리 인사.",
        })
        .mockResolvedValueOnce({
          text: "MODE: SEARCH\nCATEGORY: MENU\nBRIEF: 실제 음식 메뉴판 사진",
        }) // extractRequestedImageBrief
        .mockResolvedValue({ text: "예" }) // 이후 모든 비전/매칭 호출 공용 폴백

      const { content: result } = await generateNaverDraft({
        ...mockPost,
        aiInstructions: "음식 메뉴판 사진 웹 검색을 통해 추가해줘",
        contentAttachments: [
          { kind: "image", url: "https://s3.example.com/old-menu.jpg", label: "메뉴판 사진" },
        ],
      })

      expect(result).toContain(
        "[사진 원본 - 위치 유지, 절대 수정/삭제/설명 창작 금지: https://search.example.com/real-menu.jpg]"
      )
      // 기존 첨부 사진도 "전부 포함 불변식"에 따라 결과에서 사라지지 않아야 한다
      expect(result).toContain("https://s3.example.com/old-menu.jpg")
      // 각 사진은 한 번씩만 등장해야 한다(중복 삽입 없음)
      expect(result.split("https://search.example.com/real-menu.jpg").length - 1).toBe(1)
      expect(result.split("https://s3.example.com/old-menu.jpg").length - 1).toBe(1)
    })

    it("링크 첨부는 마커로 사용자 메시지에 들어가지만, 사진 첨부는 URL 마커 없이 캡션 힌트만 들어간다", async () => {
      process.env.LLM_API_KEY = "test-key"
      generateContentMock.mockResolvedValueOnce({ text: "생성된 초안 내용" })

      await generateNaverDraft({
        ...mockPost,
        contentAttachments: [
          { kind: "image", url: "https://s3.example.com/photo.jpg", label: "가게 전경" },
          { kind: "link", url: "https://map.naver.com/p/place/123" },
        ],
      })

      const callArgs = generateContentMock.mock.calls[0][0]
      // 사진 URL은 LLM이 보지 못하게 해서 마커 훼손(예: "📷첨부 사진"으로 임의 변경) 위험을 차단한다
      expect(callArgs.contents).not.toContain("https://s3.example.com/photo.jpg")
      expect(callArgs.contents).toContain("첨부된 사진 설명")
      expect(callArgs.contents).toContain("가게 전경")
      expect(callArgs.contents).toContain(
        "[참고링크 - 지도/메뉴/리뷰 등 실제로 확인되는 내용만 반영: https://map.naver.com/p/place/123]"
      )
    })

    it("사진 첨부가 여러 장이면 개수와 함께 사진 개수만큼 문단을 나눠 쓰라는 안내가 사용자 메시지에 들어간다", async () => {
      process.env.LLM_API_KEY = "test-key"
      generateContentMock.mockResolvedValueOnce({ text: "생성된 초안 내용" })

      await generateNaverDraft({
        ...mockPost,
        contentAttachments: [
          { kind: "image", url: "https://s3.example.com/a.jpg", label: "가게 전경" },
          { kind: "image", url: "https://s3.example.com/b.jpg", label: "우니초밥" },
        ],
      })

      const callArgs = generateContentMock.mock.calls[0][0]
      expect(callArgs.contents).toContain("첨부된 사진 설명 (총 2장")
      expect(callArgs.contents).toContain("사진 개수만큼 문단으로 나눠 쓰세요")
    })

    it("지도 URL에 place ID가 있으면 그 ID로 상세 정보를 조회해 확인된 매장 정보에 반영한다", async () => {
      process.env.LLM_API_KEY = "test-key"
      fetchNaverPlaceDetailMock.mockResolvedValueOnce({
        name: "잇키",
        address: "인천 부평구 청천동 366-37",
        roadAddress: "인천 부평구 마장로 397 1층",
        telephone: "0507-1490-0634",
      })
      generateContentMock.mockResolvedValueOnce({ text: "생성된 초안 내용" })

      await generateNaverDraft({
        ...mockPost,
        // 상호명("잇키")만으로 텍스트 검색하면 실측에서 완전히 다른 지점(부평→송도)을
        // 잘못 매칭하는 사고가 확인되어, 사용자가 첨부한 URL의 place ID를 최우선으로 쓴다.
        contentAttachments: [
          { kind: "link", url: "https://map.naver.com/p/search/잇키/place/1370160067" },
        ],
      })

      expect(fetchNaverPlaceDetailMock).toHaveBeenCalledWith("1370160067")
      expect(searchNaverPlaceMock).not.toHaveBeenCalled()
      const callArgs = generateContentMock.mock.calls[0][0]
      expect(callArgs.contents).toContain("확인된 매장 정보")
      expect(callArgs.contents).toContain("인천 부평구 마장로 397 1층")
      expect(callArgs.contents).toContain("0507-1490-0634")
    })

    it("네이버 플레이스에 영업시간 정보가 있으면 그대로 확인된 매장 정보에 반영한다", async () => {
      process.env.LLM_API_KEY = "test-key"
      fetchNaverPlaceDetailMock.mockResolvedValueOnce({
        name: "잇키",
        roadAddress: "인천 부평구 마장로 397 1층",
        businessHours: "매일 11:00 - 22:00",
      })
      generateContentMock.mockResolvedValueOnce({ text: "생성된 초안 내용" })

      await generateNaverDraft({
        ...mockPost,
        contentAttachments: [
          { kind: "link", url: "https://map.naver.com/p/search/잇키/place/1370160067" },
        ],
      })

      const callArgs = generateContentMock.mock.calls[0][0]
      expect(callArgs.contents).toContain("영업시간: 매일 11:00 - 22:00")
      expect(inferFacilityFromReviewsMock).not.toHaveBeenCalledWith(
        expect.anything(),
        expect.anything(),
        "영업시간"
      )
    })

    it("영업시간은 매장 주요 정보에 반드시 포함돼야 하므로, 공식 데이터에 없으면 블로그 리뷰로 보완한다 (회귀 테스트)", async () => {
      // 실측 확인된 사고: 네이버 플레이스 페이지 구조상 isBizHourMissing이 true로
      // 표시되는 매장이 적지 않은데(실제로는 요일별 영업시간 데이터가 존재해도), 기존
      // 코드는 이 경우 영업시간을 아예 생략했다. 화장실 정보와 동일한 방식(리뷰 검색
      // 보완)으로 영업시간도 반드시 채워야 한다는 요청.
      process.env.LLM_API_KEY = "test-key"
      fetchNaverPlaceDetailMock.mockResolvedValueOnce({
        name: "잇키",
        roadAddress: "인천 부평구 마장로 397 1층",
        // businessHours 없음(공식 데이터 누락 상황 재현)
      })
      inferFacilityFromReviewsMock.mockImplementation(async (_apiKey, _placeName, facility) =>
        facility === "영업시간" ? "매일 11:00-21:00" : null
      )
      generateContentMock.mockResolvedValueOnce({ text: "생성된 초안 내용" })

      await generateNaverDraft({
        ...mockPost,
        contentAttachments: [
          { kind: "link", url: "https://map.naver.com/p/search/잇키/place/1370160067" },
        ],
      })

      expect(inferFacilityFromReviewsMock).toHaveBeenCalledWith(
        expect.anything(),
        "잇키",
        "영업시간"
      )
      const callArgs = generateContentMock.mock.calls[0][0]
      expect(callArgs.contents).toContain("영업시간(리뷰 기준, 참고용): 매일 11:00-21:00")
    })

    it("aiInstructions로 단품 가격 표기를 요청하면, 노션 본문에 가격이 없어도 리뷰에서 확인된 가격이 '확인된 매장 정보'에 포함된다", async () => {
      // 사용자가 지도 링크는 첨부했지만 본문에는 메뉴 가격을 적지 않은 상황을 재현한다.
      // 시스템 프롬프트는 "확인되지 않은 가격은 지어내지 마라"를 강하게 명시하므로,
      // 가격이 이 "확인된 매장 정보" 블록에 실려야만 aiInstructions의 "가격도 표기해줘"
      // 요청을 모델이 안전하게 수행할 수 있다.
      process.env.LLM_API_KEY = "test-key"
      fetchNaverPlaceDetailMock.mockResolvedValueOnce({
        name: "잇키",
        roadAddress: "인천 부평구 마장로 397 1층",
      })
      inferMenuPricesFromReviewsMock.mockResolvedValueOnce("아메리카노 4500원\n라떼 5000원")
      generateContentMock.mockResolvedValueOnce({ text: "생성된 초안 내용" })

      await generateNaverDraft({
        ...mockPost,
        aiInstructions: "각 단품 메뉴를 소개할 때, 단품 가격도 표기해줘",
        contentAttachments: [
          { kind: "link", url: "https://map.naver.com/p/search/잇키/place/1370160067" },
        ],
      })

      expect(inferMenuPricesFromReviewsMock).toHaveBeenCalledWith(expect.anything(), "잇키")
      const callArgs = generateContentMock.mock.calls[0][0]
      expect(callArgs.contents).toContain(
        "메뉴 가격(리뷰 기준, 참고용):\n아메리카노 4500원\n라떼 5000원"
      )
    })

    it("지도 링크가 있으면(place ID 확인됨) 대표 사진은 상호명 텍스트 웹 검색이 아니라 place ID로 등록된 실제 매장 사진만 시도한다 (회귀 테스트)", async () => {
      // 과거에는 이 시나리오에서 상호명 텍스트("미우치 외관")로 웹 전체를 검색했는데,
      // 동명의 다른 가게나 무관한 사진이 섞이는 사고가 실측 확인됐다. 지도 링크로 place
      // ID가 확인되면(실제 등록 사진 유무와 무관하게) 텍스트 웹 검색으로 새지 않는다 —
      // place ID 기준 검증은 src/lib/thumbnail.test.ts에서 별도로 검증한다.
      process.env.LLM_API_KEY = "test-key"
      fetchNaverPlaceDetailMock.mockResolvedValueOnce({
        name: "미우치",
        address: "경기 부천시 원미구 중동로248번길 52",
        roadAddress: "경기 부천시 원미구 중동로248번길 52 1층",
      })
      generateContentMock.mockResolvedValueOnce({
        text: "안녕하세요.\n\n첫 번째 이야기입니다 여기에는 사진이 들어갈 만큼 충분히 긴 본문 내용이 있습니다.\n\n마무리 인사.",
      })

      await generateNaverDraft({
        ...mockPost,
        title: "[부천/신중동] 편안하게 먹을 수 있는 오마카세, 미우치",
        contentAttachments: [
          { kind: "image", url: "https://s3.example.com/food.jpg", label: "음식 사진" },
          { kind: "link", url: "https://map.naver.com/p/entry/place/1377140070" },
        ],
      })

      expect(fetchNaverPlacePhotosMock).toHaveBeenCalledWith("1377140070", 4)
      expect(searchRealImagesMock).not.toHaveBeenCalledWith("미우치 외관", 5)
    })

    it("place ID 조회가 실패하면 URL의 검색어로 지역 검색을 시도한다(제목은 쓰지 않음)", async () => {
      process.env.LLM_API_KEY = "test-key"
      fetchNaverPlaceDetailMock.mockResolvedValueOnce(null)
      searchNaverPlaceMock.mockResolvedValueOnce({
        name: "잇키",
        address: "인천 부평구 청천동 366-37",
        roadAddress: "인천 부평구 마장로 397 1층",
      })
      generateContentMock.mockResolvedValueOnce({ text: "생성된 초안 내용" })

      await generateNaverDraft({
        ...mockPost,
        title: "이 제목은 검색에 쓰이면 안 됨",
        contentAttachments: [
          {
            kind: "link",
            url: "https://map.naver.com/p/search/place/1370160067?searchText=%EC%9E%87%ED%82%A4",
          },
        ],
      })

      expect(fetchNaverPlaceDetailMock).toHaveBeenCalledWith("1370160067")
      expect(searchNaverPlaceMock).toHaveBeenCalledWith("잇키")
    })

    it("URL에 place ID도 없고 검색어 추출도 안 되면 확인된 매장 정보 없이 url_context에만 의존한다", async () => {
      process.env.LLM_API_KEY = "test-key"
      generateContentMock.mockResolvedValueOnce({ text: "생성된 초안 내용" })

      await generateNaverDraft({
        ...mockPost,
        contentAttachments: [{ kind: "link", url: "https://map.naver.com/p/abc" }],
      })

      expect(fetchNaverPlaceDetailMock).not.toHaveBeenCalled()
      expect(searchNaverPlaceMock).not.toHaveBeenCalled()
      const callArgs = generateContentMock.mock.calls[0][0]
      expect(callArgs.contents).not.toContain("확인된 매장 정보")
    })

    it("지도 링크가 없으면 place 조회를 시도하지 않는다", async () => {
      process.env.LLM_API_KEY = "test-key"
      generateContentMock.mockResolvedValueOnce({ text: "생성된 초안 내용" })

      await generateNaverDraft({
        ...mockPost,
        contentAttachments: [{ kind: "link", url: "https://example.com/review/123" }],
      })

      expect(fetchNaverPlaceDetailMock).not.toHaveBeenCalled()
      expect(searchNaverPlaceMock).not.toHaveBeenCalled()
    })

    it("url_context 툴이 항상 활성화된 상태로 호출된다", async () => {
      process.env.LLM_API_KEY = "test-key"
      generateContentMock.mockResolvedValueOnce({ text: "생성된 초안 내용" })

      await generateNaverDraft(mockPost)

      const callArgs = generateContentMock.mock.calls[0][0]
      expect(callArgs.config.tools).toEqual([{ urlContext: {} }])
    })

    it("url_context 메타데이터가 있어도 경고 문구를 붙이지 않는다(경고 기능 제거됨)", async () => {
      process.env.LLM_API_KEY = "test-key"
      generateContentMock.mockResolvedValueOnce({
        text: "생성된 초안 내용",
        candidates: [
          {
            urlContextMetadata: {
              urlMetadata: [
                { retrievedUrl: "https://place.map.naver.com/12345", urlRetrievalStatus: "URL_RETRIEVAL_STATUS_ERROR" },
              ],
            },
          },
        ],
      })

      const { content: result } = await generateNaverDraft(mockPost)

      expect(result).toBe("생성된 초안 내용")
    })

    it("스타일 가이드가 있으면 systemInstruction에 포함된다", async () => {
      process.env.LLM_API_KEY = "test-key"
      generateContentMock.mockResolvedValueOnce({ text: "생성된 초안 내용" })

      await generateNaverDraft(mockPost, "커스텀 스타일 가이드입니다")

      const callArgs = generateContentMock.mock.calls[0][0]
      expect(callArgs.config.systemInstruction).toContain("커스텀 스타일 가이드입니다")
    })

    it("카테고리에 맞는 실제 블로그 스타일 참고가 systemInstruction에 포함된다", async () => {
      process.env.LLM_API_KEY = "test-key"
      generateContentMock.mockResolvedValueOnce({ text: "생성된 초안 내용" })

      await generateNaverDraft({ ...mockPost, category: "맛집" })

      const callArgs = generateContentMock.mock.calls[0][0]
      expect(callArgs.config.systemInstruction).toContain("욤뇸뇸일지")
    })

    it("카테고리별로 서로 다른 스타일 참고가 들어간다", async () => {
      process.env.LLM_API_KEY = "test-key"
      generateContentMock.mockResolvedValue({ text: "생성된 초안 내용" })

      await generateNaverDraft({ ...mockPost, category: "결혼" })
      expect(generateContentMock.mock.calls[0][0].config.systemInstruction).toContain(
        "결혼일지"
      )

      await generateNaverDraft({ ...mockPost, category: "알수없는카테고리" })
      expect(generateContentMock.mock.calls[1][0].config.systemInstruction).not.toContain(
        "카테고리별 글 구성 참고"
      )
    })

    it("응답에 텍스트가 없으면 에러를 던진다", async () => {
      process.env.LLM_API_KEY = "test-key"
      generateContentMock.mockResolvedValueOnce({ text: undefined })

      await expect(generateNaverDraft(mockPost)).rejects.toThrow(
        "LLM 응답에서 텍스트를 추출할 수 없습니다."
      )
    })

    it("429 에러 발생 시 재시도 후 최종 실패하면 에러를 전파한다", async () => {
      vi.useFakeTimers()
      process.env.LLM_API_KEY = "test-key"
      const { ApiError } = await import("@google/genai")
      generateContentMock.mockRejectedValue(new ApiError({ message: "Too Many Requests", status: 429 }))

      const promise = generateNaverDraft(mockPost)
      const assertion = expect(promise).rejects.toMatchObject({ status: 429 })
      await vi.runAllTimersAsync()
      await assertion

      // 모델마다 최초 시도 + GEMINI_RATE_LIMIT.MAX_RETRIES(3) 재시도 = 4회,
      // 모든 모델이 계속 429면 체인 전체를 소진하고 마지막 에러를 전파한다.
      expect(generateContentMock).toHaveBeenCalledTimes(4 * MODEL_FALLBACK_CHAIN.length)
      // Groq 키가 없는(기본) 상태이므로 Groq 시도도 null로 끝나고 그대로 에러를 던진다.
      expect(generateGroqTextMock).toHaveBeenCalledTimes(1)
      vi.useRealTimers()
    })

    it("Gemini 모델이 전부 소진되어도 Groq가 텍스트를 반환하면 그 결과로 초안을 생성한다", async () => {
      vi.useFakeTimers()
      process.env.LLM_API_KEY = "test-key"
      const { ApiError } = await import("@google/genai")
      generateContentMock.mockRejectedValue(new ApiError({ message: "Too Many Requests", status: 429 }))
      generateGroqTextMock.mockResolvedValueOnce("Groq가 생성한 초안 내용")

      const promise = generateNaverDraft(mockPost)
      await vi.runAllTimersAsync()
      const { content: result } = await promise

      expect(result).toBe("Groq가 생성한 초안 내용")
      expect(generateContentMock).toHaveBeenCalledTimes(4 * MODEL_FALLBACK_CHAIN.length)
      expect(generateGroqTextMock).toHaveBeenCalledTimes(1)
      vi.useRealTimers()
    })

    it("Gemini 모델과 Groq 모두 실패하면(Groq도 null) 기존과 동일하게 마지막 에러를 던진다", async () => {
      vi.useFakeTimers()
      process.env.LLM_API_KEY = "test-key"
      const { ApiError } = await import("@google/genai")
      generateContentMock.mockRejectedValue(new ApiError({ message: "Too Many Requests", status: 429 }))
      generateGroqTextMock.mockResolvedValueOnce(null)

      const promise = generateNaverDraft(mockPost)
      const assertion = expect(promise).rejects.toMatchObject({ status: 429 })
      await vi.runAllTimersAsync()
      await assertion

      expect(generateGroqTextMock).toHaveBeenCalledTimes(1)
      vi.useRealTimers()
    })

    it("429 에러가 재시도 중 정상 응답으로 회복되면 결과를 반환한다", async () => {
      vi.useFakeTimers()
      process.env.LLM_API_KEY = "test-key"
      const { ApiError } = await import("@google/genai")
      generateContentMock
        .mockRejectedValueOnce(new ApiError({ message: "Too Many Requests", status: 429 }))
        .mockResolvedValueOnce({ text: "재시도 후 생성된 초안" })

      const promise = generateNaverDraft(mockPost)
      await vi.runAllTimersAsync()
      const { content: result } = await promise

      expect(result).toBe("재시도 후 생성된 초안")
      expect(generateContentMock).toHaveBeenCalledTimes(2)
      vi.useRealTimers()
    })

    it("첫 모델이 재시도 끝에 계속 429면 다음 모델로 자동 전환해 초안을 생성한다", async () => {
      vi.useFakeTimers()
      process.env.LLM_API_KEY = "test-key"
      const { ApiError } = await import("@google/genai")
      generateContentMock
        .mockRejectedValueOnce(new ApiError({ message: "Too Many Requests", status: 429 }))
        .mockRejectedValueOnce(new ApiError({ message: "Too Many Requests", status: 429 }))
        .mockRejectedValueOnce(new ApiError({ message: "Too Many Requests", status: 429 }))
        .mockRejectedValueOnce(new ApiError({ message: "Too Many Requests", status: 429 }))
        .mockResolvedValueOnce({ text: "두 번째 모델이 생성한 초안" })

      const promise = generateNaverDraft(mockPost)
      await vi.runAllTimersAsync()
      const { content: result } = await promise

      expect(result).toBe("두 번째 모델이 생성한 초안")
      // 첫 모델: 최초 시도 + 재시도 3회 = 4회, 두 번째 모델: 1회 = 총 5회
      expect(generateContentMock).toHaveBeenCalledTimes(5)
      expect(generateContentMock.mock.calls[4][0].model).toBe(MODEL_FALLBACK_CHAIN[1])
    })

    it("첫 모델이 404(미지원)면 재시도 없이 즉시 다음 모델로 전환한다", async () => {
      process.env.LLM_API_KEY = "test-key"
      const { ApiError } = await import("@google/genai")
      generateContentMock
        .mockRejectedValueOnce(new ApiError({ message: "Not Found", status: 404 }))
        .mockResolvedValueOnce({ text: "두 번째 모델이 생성한 초안" })

      const { content: result } = await generateNaverDraft(mockPost)

      expect(result).toBe("두 번째 모델이 생성한 초안")
      // 404는 재시도하지 않으므로 첫 모델 1회 + 두 번째 모델 1회 = 총 2회
      expect(generateContentMock).toHaveBeenCalledTimes(2)
    })

    it("503(일시 과부하) 에러가 재시도 중 정상 응답으로 회복되면 결과를 반환한다", async () => {
      vi.useFakeTimers()
      process.env.LLM_API_KEY = "test-key"
      const { ApiError } = await import("@google/genai")
      generateContentMock
        .mockRejectedValueOnce(new ApiError({ message: "UNAVAILABLE", status: 503 }))
        .mockResolvedValueOnce({ text: "재시도 후 생성된 초안" })

      const promise = generateNaverDraft(mockPost)
      await vi.runAllTimersAsync()
      const { content: result } = await promise

      expect(result).toBe("재시도 후 생성된 초안")
      expect(generateContentMock).toHaveBeenCalledTimes(2)
      vi.useRealTimers()
    })

    it("첫 모델이 재시도 끝에 계속 503이면 다음 모델로 자동 전환해 초안을 생성한다", async () => {
      vi.useFakeTimers()
      process.env.LLM_API_KEY = "test-key"
      const { ApiError } = await import("@google/genai")
      generateContentMock
        .mockRejectedValueOnce(new ApiError({ message: "UNAVAILABLE", status: 503 }))
        .mockRejectedValueOnce(new ApiError({ message: "UNAVAILABLE", status: 503 }))
        .mockRejectedValueOnce(new ApiError({ message: "UNAVAILABLE", status: 503 }))
        .mockRejectedValueOnce(new ApiError({ message: "UNAVAILABLE", status: 503 }))
        .mockResolvedValueOnce({ text: "두 번째 모델이 생성한 초안" })

      const promise = generateNaverDraft(mockPost)
      await vi.runAllTimersAsync()
      const { content: result } = await promise

      expect(result).toBe("두 번째 모델이 생성한 초안")
      expect(generateContentMock).toHaveBeenCalledTimes(5)
      expect(generateContentMock.mock.calls[4][0].model).toBe(MODEL_FALLBACK_CHAIN[1])
    })

    it("사진이 부족하면 서술형 문단 앞에 AI 생성 이미지가 삽입된다 (allowAiFallback=true인 카테고리만)", async () => {
      process.env.LLM_API_KEY = "test-key"
      generateContentMock
        .mockResolvedValueOnce({
          text: "안녕하세요.\n\n첫 번째 이야기입니다 여기에는 사진이 들어갈 만큼 충분히 긴 본문 내용이 있습니다.\n\n두 번째 이야기입니다 여기에도 사진이 들어갈 만큼 충분히 긴 본문 내용이 있습니다.\n\n마무리 인사.",
        })
        .mockResolvedValueOnce({
          candidates: [
            { content: { parts: [{ inlineData: { data: "IMG1", mimeType: "image/png" } }] } },
          ],
        })
        .mockResolvedValueOnce({
          candidates: [
            { content: { parts: [{ inlineData: { data: "IMG2", mimeType: "image/png" } }] } },
          ],
        })

      // category="기타" (allowAiFallback=true, aiImageCount=2) — 후보 문단이 2개뿐이라 둘 다 삽입 대상이 됨
      const { content: result } = await generateNaverDraft({ ...mockPost, category: "기타" })

      expect(result).toBe(
        "안녕하세요.\n\n[사진 원본 - 위치 유지, 절대 수정/삭제/설명 창작 금지: data:image/png;base64,IMG1]\n\n첫 번째 이야기입니다 여기에는 사진이 들어갈 만큼 충분히 긴 본문 내용이 있습니다.\n\n[사진 원본 - 위치 유지, 절대 수정/삭제/설명 창작 금지: data:image/png;base64,IMG2]\n\n두 번째 이야기입니다 여기에도 사진이 들어갈 만큼 충분히 긴 본문 내용이 있습니다.\n\n마무리 인사."
      )
      expect(generateContentMock).toHaveBeenCalledTimes(3)
    })

    it("첨부 사진이 카테고리 기준 개수만큼 있으면 부족분 검색/생성 없이 첨부 사진만 프로그래밍적으로 삽입한다", async () => {
      process.env.LLM_API_KEY = "test-key"
      generateContentMock.mockResolvedValueOnce({
        text: "안녕하세요.\n\n첫 번째 문단 내용입니다 여기에는 사진이 들어갈 만큼 충분히 긴 내용이 있습니다.\n\n두 번째 문단 내용입니다 여기에도 사진이 들어갈 만큼 충분히 긴 내용이 있습니다.\n\n세 번째 문단 내용입니다 여기에도 사진이 들어갈 만큼 충분히 긴 내용이 있습니다.\n\n네 번째 문단 내용입니다 여기에도 사진이 들어갈 만큼 충분히 긴 내용이 있습니다.\n\n마무리 인사.",
      })

      const { content: result } = await generateNaverDraft({
        ...mockPost, // 맛집, aiImageCount 4
        contentAttachments: [
          { kind: "image", url: "https://example.com/1.jpg" },
          { kind: "image", url: "https://example.com/2.jpg" },
          { kind: "image", url: "https://example.com/3.jpg" },
          { kind: "image", url: "https://example.com/4.jpg" },
        ],
      })

      expect(result).toContain(
        "[사진 원본 - 위치 유지, 절대 수정/삭제/설명 창작 금지: https://example.com/1.jpg]"
      )
      expect(result).toContain(
        "[사진 원본 - 위치 유지, 절대 수정/삭제/설명 창작 금지: https://example.com/2.jpg]"
      )
      expect(result).toContain(
        "[사진 원본 - 위치 유지, 절대 수정/삭제/설명 창작 금지: https://example.com/3.jpg]"
      )
      expect(result).toContain(
        "[사진 원본 - 위치 유지, 절대 수정/삭제/설명 창작 금지: https://example.com/4.jpg]"
      )
      // 텍스트 생성 1회 + 이미지-문단 LLM 매칭 시도 1회. 캡션 배치 분석은 이미지
      // 다운로드(fetch)가 테스트 환경에서 항상 실패하도록 mock되어 있어(fetchMock
      // 기본값) 비전 모델 호출까지 가지 않고 조용히 빈 캡션으로 폴백하지만, 첨부
      // 사진이 있으면(nonDessertEntries.length > 0) 캡션이 비어 있어도 매칭 시도
      // 자체는 항상 1회 발생한다(응답이 없으면 결정론적 폴백으로 넘어감).
      expect(generateContentMock).toHaveBeenCalledTimes(2)
      // 부족분 채우기 검색은 없지만, 외관 사진이 없어 대표 사진 검색은 한 번 시도한다
      expect(searchRealImagesMock).toHaveBeenCalledWith("테스트 포스트 외관", 5)
    })

    it("첨부 사진에 label(Notion 파일명 등)이 있어도 마커에는 캡션을 붙이지 않는다(파일명 노출 방지)", async () => {
      process.env.LLM_API_KEY = "test-key"
      generateContentMock.mockResolvedValueOnce({
        text: "안녕하세요.\n\n첫 번째 이야기입니다 여기에는 사진이 들어갈 만큼 충분히 긴 본문 내용이 있습니다.\n\n마무리 인사.",
      })

      const { content: result } = await generateNaverDraft({
        ...mockPost,
        contentAttachments: [
          { kind: "image", url: "https://example.com/1.jpg", label: "20180206_195520.jpg" },
        ],
      })

      expect(result).toContain(
        "[사진 원본 - 위치 유지, 절대 수정/삭제/설명 창작 금지: https://example.com/1.jpg]"
      )
      expect(result).not.toContain("20180206_195520.jpg")
    })

    it("첨부 사진이 카테고리 기준 개수보다 부족하면 첨부 사진을 먼저 배치하고 나머지만 검색/생성으로 채운다", async () => {
      process.env.LLM_API_KEY = "test-key"
      searchRealImagesMock.mockResolvedValue(["https://search.example.com/real.jpg"])
      generateContentMock.mockResolvedValueOnce({
        text: "안녕하세요.\n\n첫 번째 문단 내용입니다 여기에는 사진이 들어갈 만큼 충분히 긴 내용이 있습니다.\n\n두 번째 문단 내용입니다 여기에도 사진이 들어갈 만큼 충분히 긴 내용이 있습니다.\n\n마무리 인사.",
      })

      const { content: result } = await generateNaverDraft({
        ...mockPost, // 맛집, aiImageCount 4 → 첨부 1장 + 부족분 3장 시도(문단 후보는 2개뿐)
        contentAttachments: [{ kind: "image", url: "https://example.com/attached.jpg" }],
      })

      expect(result).toContain(
        "[사진 원본 - 위치 유지, 절대 수정/삭제/설명 창작 금지: https://example.com/attached.jpg]"
      )
      expect(result).toContain(
        "[사진 원본 - 위치 유지, 절대 수정/삭제/설명 창작 금지: https://search.example.com/real.jpg]"
      )
    })

    it("이미지 생성에 실패한 자리는 조용히 건너뛰고 나머지 텍스트는 그대로 유지한다", async () => {
      process.env.LLM_API_KEY = "test-key"
      generateContentMock
        .mockResolvedValueOnce({
          text: "안녕하세요.\n\n첫 번째 이야기입니다 여기에는 사진이 들어갈 만큼 충분히 긴 본문 내용이 있습니다.\n\n마무리 인사.",
        })
        .mockRejectedValueOnce(new Error("이미지 생성 실패"))

      const { content: result } = await generateNaverDraft(mockPost)

      expect(result).toBe("안녕하세요.\n\n첫 번째 이야기입니다 여기에는 사진이 들어갈 만큼 충분히 긴 본문 내용이 있습니다.\n\n마무리 인사.")
    })

    it("allowAiFallback=false 카테고리(나들이/맛집)는 슬롯마다 다른 검색어로 네이버 이미지 검색을 하되 AI 폴백을 하지 않는다", async () => {
      process.env.LLM_API_KEY = "test-key"
      searchRealImagesMock
        .mockResolvedValueOnce(["https://search.example.com/real1.jpg"])
        .mockResolvedValueOnce(["https://search.example.com/real2.jpg"])
      generateContentMock.mockResolvedValueOnce({
        text: "안녕하세요.\n\n첫 번째 이야기입니다 여기에는 사진이 들어갈 만큼 충분히 긴 본문 내용이 있습니다.\n\n두 번째 이야기입니다 여기에도 사진이 들어갈 만큼 충분히 긴 본문 내용이 있습니다.\n\n마무리 인사.",
      })

      // mockPost.category === "맛집" (allowAiFallback=false), tags === ["서울", "카페"]
      const { content: result } = await generateNaverDraft(mockPost)

      expect(result).toBe(
        "안녕하세요.\n\n[사진 원본 - 위치 유지, 절대 수정/삭제/설명 창작 금지: https://search.example.com/real1.jpg]\n\n첫 번째 이야기입니다 여기에는 사진이 들어갈 만큼 충분히 긴 본문 내용이 있습니다.\n\n[사진 원본 - 위치 유지, 절대 수정/삭제/설명 창작 금지: https://search.example.com/real2.jpg]\n\n두 번째 이야기입니다 여기에도 사진이 들어갈 만큼 충분히 긴 본문 내용이 있습니다.\n\n마무리 인사."
      )
      // 텍스트 생성 1회만 호출되고, 이미지 생성(AI)은 호출되지 않는다
      expect(generateContentMock).toHaveBeenCalledTimes(1)
      // 슬롯마다 제목 + 서로 다른 태그를 조합한 검색어를 사용한다(본문과 무관한 이미지 재사용 방지)
      expect(searchRealImagesMock).toHaveBeenNthCalledWith(1, "테스트 포스트 서울", 8)
      expect(searchRealImagesMock).toHaveBeenNthCalledWith(2, "테스트 포스트 카페", 8)
    })

    it("첨부 지도 URL에 place ID가 있으면 키워드 검색보다 그 장소의 실제 사진을 먼저 쓴다", async () => {
      process.env.LLM_API_KEY = "test-key"
      fetchNaverPlacePhotosMock.mockResolvedValueOnce([
        "https://ldb-phinf.pstatic.net/place-photo-1.jpg",
      ])
      generateContentMock.mockResolvedValueOnce({
        text: "안녕하세요.\n\n첫 번째 이야기입니다 여기에는 사진이 들어갈 만큼 충분히 긴 본문 내용이 있습니다.\n\n마무리 인사.",
      })

      const { content: result } = await generateNaverDraft({
        ...mockPost,
        contentAttachments: [
          { kind: "link", url: "https://map.naver.com/p/search/잇키/place/1370160067" },
        ],
      })

      expect(fetchNaverPlacePhotosMock).toHaveBeenCalledWith("1370160067", expect.any(Number))
      expect(result).toContain(
        "[사진 원본 - 위치 유지, 절대 수정/삭제/설명 창작 금지: https://ldb-phinf.pstatic.net/place-photo-1.jpg]"
      )
      expect(searchRealImagesMock).not.toHaveBeenCalled() // place 사진으로 채워졌으니 키워드 검색은 하지 않음
    })

    it("서로 다른 슬롯이 같은 이미지를 고르면 뒤 슬롯은 비워 중복 삽입을 막는다 (슬롯은 병렬 처리되어 실시간 조율은 하지 않음)", async () => {
      process.env.LLM_API_KEY = "test-key"
      // 두 슬롯 모두 검색 결과의 첫 번째 후보(shared.jpg)를 고르므로 겹친다.
      // 슬롯은 서로 독립적으로 병렬 실행되어(성능/타임아웃 개선 목적) 다른 슬롯이
      // 무엇을 골랐는지 실시간으로 알 수 없으므로, 대체 후보를 찾는 대신 뒤 슬롯을 비운다.
      searchRealImagesMock.mockResolvedValue([
        "https://search.example.com/shared.jpg",
        "https://search.example.com/onlyB.jpg",
      ])
      generateContentMock.mockResolvedValueOnce({
        text: "안녕하세요.\n\n첫 번째 이야기입니다 여기에는 사진이 들어갈 만큼 충분히 긴 본문 내용이 있습니다.\n\n두 번째 이야기입니다 여기에도 사진이 들어갈 만큼 충분히 긴 본문 내용이 있습니다.\n\n마무리 인사.",
      })

      const { content: result } = await generateNaverDraft(mockPost)

      // shared.jpg는 한 번만 삽입되고, 중복된 두 번째 선택은 비워진다.
      const occurrences = result.split("shared.jpg").length - 1
      expect(occurrences).toBe(1)
      expect(result).not.toContain("onlyB.jpg")
    })

    it("본문과 무관하다고 검증된 후보는 건너뛰고 관련 있는 다음 후보를 사용한다", async () => {
      process.env.LLM_API_KEY = "test-key"
      searchRealImagesMock.mockResolvedValueOnce([
        "https://search.example.com/unrelated.jpg",
        "https://search.example.com/related.jpg",
      ])
      verifyImageRelevanceMock
        .mockResolvedValueOnce("irrelevant") // 첫 후보는 본문과 무관
        .mockResolvedValueOnce("relevant") // 두 번째 후보는 관련 있음
      generateContentMock.mockResolvedValueOnce({
        text: "안녕하세요.\n\n첫 번째 이야기입니다 여기에는 사진이 들어갈 만큼 충분히 긴 본문 내용이 있습니다.\n\n마무리 인사.",
      })

      const { content: result } = await generateNaverDraft(mockPost)

      expect(result).toContain(
        "[사진 원본 - 위치 유지, 절대 수정/삭제/설명 창작 금지: https://search.example.com/related.jpg]"
      )
      expect(result).not.toContain("unrelated.jpg")
      expect(generateContentMock).toHaveBeenCalledTimes(1) // AI 생성으로 폴백하지 않음
    })

    it("검증 모델 호출 자체가 실패(unknown)하면 무관 판정과 동일하게 후보를 건너뛰고 AI 생성으로 폴백한다 (allowAiFallback=true인 경우만)", async () => {
      process.env.LLM_API_KEY = "test-key"
      searchRealImagesMock.mockResolvedValueOnce(["https://search.example.com/unverified.jpg"])
      verifyImageRelevanceMock.mockResolvedValueOnce("unknown") // 검증 모델 할당량 소진 등
      generateContentMock
        .mockResolvedValueOnce({
          text: "안녕하세요.\n\n첫 번째 이야기입니다 여기에는 사진이 들어갈 만큼 충분히 긴 본문 내용이 있습니다.\n\n마무리 인사.",
        })
        .mockResolvedValueOnce({
          candidates: [
            { content: { parts: [{ inlineData: { data: "IMG1", mimeType: "image/png" } }] } },
          ],
        })
        // 후보 문단이 1개뿐이라도 목표 이미지 개수(기타=2)만큼 부족분 슬롯이 전부 시도되므로
        // (셀렉트 포인트 순환 수정 이후의 정상 동작 — 과거엔 두 번째 슬롯이 조용히 누락됐음)
        // 두 번째 슬롯용 AI 생성 응답도 큐에 넣어준다.
        .mockResolvedValueOnce({
          candidates: [
            { content: { parts: [{ inlineData: { data: "IMG2", mimeType: "image/png" } }] } },
          ],
        })

      const { content: result } = await generateNaverDraft({ ...mockPost, category: "기타" })

      expect(result).not.toContain("unverified.jpg")
      expect(result).toContain(
        "[사진 원본 - 위치 유지, 절대 수정/삭제/설명 창작 금지: data:image/png;base64,IMG1]"
      )
      expect(result).toContain(
        "[사진 원본 - 위치 유지, 절대 수정/삭제/설명 창작 금지: data:image/png;base64,IMG2]"
      )
      expect(generateContentMock).toHaveBeenCalledTimes(3) // 텍스트 생성 + AI 이미지 생성 2회(부족분 슬롯 2개 전부 시도)
    })

    it("슬롯당 검증 시도가 최대값(6회)를 넘으면 AI 생성으로 폴백한다 (allowAiFallback=true인 경우만)", async () => {
      process.env.LLM_API_KEY = "test-key"
      searchRealImagesMock.mockResolvedValueOnce([
        "https://search.example.com/a.jpg",
        "https://search.example.com/b.jpg",
        "https://search.example.com/c.jpg",
        "https://search.example.com/d.jpg",
      ])
      verifyImageRelevanceMock
        .mockResolvedValueOnce("irrelevant") // 첫 4회 모두 무관 판정
        .mockResolvedValueOnce("irrelevant")
        .mockResolvedValueOnce("irrelevant")
        .mockResolvedValueOnce("irrelevant")
        .mockResolvedValueOnce("relevant") // AI 생성 이미지는 통과
      generateContentMock
        .mockResolvedValueOnce({
          text: "안녕하세요.\n\n첫 번째 이야기입니다 여기에는 사진이 들어갈 만큼 충분히 긴 본문 내용이 있습니다.\n\n마무리 인사.",
        })
        .mockResolvedValueOnce({
          candidates: [
            { content: { parts: [{ inlineData: { data: "IMG1", mimeType: "image/png" } }] } },
          ],
        })

      const { content: result } = await generateNaverDraft({ ...mockPost, category: "기타" })

      // 검증은 총 5회: search 결과 4개 + AI 생성 이미지 1회
      expect(verifyImageRelevanceMock).toHaveBeenCalledTimes(5)
      expect(result).toContain(
        "[사진 원본 - 위치 유지, 절대 수정/삭제/설명 창작 금지: data:image/png;base64,IMG1]"
      )
    })

    it("AI 생성 이미지는 검증이 unknown이어도 그대로 채택한다 (검증 모델 전체 할당량 소진 상황 대비)", async () => {
      process.env.LLM_API_KEY = "test-key"
      searchRealImagesMock.mockResolvedValueOnce([]) // 검색 결과 없음 → AI 생성으로 폴백
      verifyImageRelevanceMock.mockResolvedValueOnce("unknown") // AI 생성 이미지 검증도 확인 불가
      generateContentMock
        .mockResolvedValueOnce({
          text: "안녕하세요.\n\n첫 번째 이야기입니다 여기에는 사진이 들어갈 만큼 충분히 긴 본문 내용이 있습니다.\n\n마무리 인사.",
        })
        .mockResolvedValueOnce({
          candidates: [
            { content: { parts: [{ inlineData: { data: "IMG1", mimeType: "image/png" } }] } },
          ],
        })
        // 목표 이미지 개수(기타=2)만큼 부족분 슬롯 2개가 전부 시도되므로 두 번째 슬롯용
        // AI 생성 응답도 큐에 넣어준다.
        .mockResolvedValueOnce({
          candidates: [
            { content: { parts: [{ inlineData: { data: "IMG2", mimeType: "image/png" } }] } },
          ],
        })

      const { content: result } = await generateNaverDraft({ ...mockPost, category: "기타" })

      // irrelevant가 아니라 unknown이므로 재생성하지 않고 첫 시도 결과를 그대로 채택
      expect(generateContentMock).toHaveBeenCalledTimes(3)
      expect(result).toContain(
        "[사진 원본 - 위치 유지, 절대 수정/삭제/설명 창작 금지: data:image/png;base64,IMG1]"
      )
      expect(result).toContain(
        "[사진 원본 - 위치 유지, 절대 수정/삭제/설명 창작 금지: data:image/png;base64,IMG2]"
      )
    })

    it("제목에 [테스트] 같은 대괄호 접두사가 있으면 검색어에서 제거한다", async () => {
      process.env.LLM_API_KEY = "test-key"
      searchRealImagesMock.mockResolvedValue(["https://search.example.com/real.jpg"])
      generateContentMock.mockResolvedValueOnce({
        text: "안녕하세요.\n\n첫 번째 이야기입니다 여기에는 사진이 들어갈 만큼 충분히 긴 본문 내용이 있습니다.\n\n마무리 인사.",
      })

      await generateNaverDraft({ ...mockPost, title: "[테스트] 부평 이자카야 잇키" })

      expect(searchRealImagesMock).toHaveBeenCalledWith("부평 이자카야 잇키 서울", 8)
    })

    it("검색 결과가 부족하면 나머지만 AI 생성으로 채운다 (allowAiFallback=true인 경우만)", async () => {
      process.env.LLM_API_KEY = "test-key"
      searchRealImagesMock
        .mockResolvedValueOnce(["https://search.example.com/real1.jpg"])
        .mockResolvedValueOnce([])
      generateContentMock
        .mockResolvedValueOnce({
          text: "안녕하세요.\n\n첫 번째 이야기입니다 여기에는 사진이 들어갈 만큼 충분히 긴 본문 내용이 있습니다.\n\n두 번째 이야기입니다 여기에도 사진이 들어갈 만큼 충분히 긴 본문 내용이 있습니다.\n\n마무리 인사.",
        })
        .mockResolvedValueOnce({
          candidates: [
            { content: { parts: [{ inlineData: { data: "IMG2", mimeType: "image/png" } }] } },
          ],
        })

      const { content: result } = await generateNaverDraft({ ...mockPost, category: "기타" })

      expect(result).toBe(
        "안녕하세요.\n\n[사진 원본 - 위치 유지, 절대 수정/삭제/설명 창작 금지: https://search.example.com/real1.jpg]\n\n첫 번째 이야기입니다 여기에는 사진이 들어갈 만큼 충분히 긴 본문 내용이 있습니다.\n\n[사진 원본 - 위치 유지, 절대 수정/삭제/설명 창작 금지: data:image/png;base64,IMG2]\n\n두 번째 이야기입니다 여기에도 사진이 들어갈 만큼 충분히 긴 본문 내용이 있습니다.\n\n마무리 인사."
      )
      expect(generateContentMock).toHaveBeenCalledTimes(2)
    })

    it("정보 카테고리(육아 등)도 검색을 먼저 시도하고, 실패하면 AI로 보완한다 (allowAiFallback=true)", async () => {
      process.env.LLM_API_KEY = "test-key"
      searchRealImagesMock.mockResolvedValueOnce([]) // 검색 결과 없음
      generateContentMock
        .mockResolvedValueOnce({
          text: "안녕하세요.\n\n첫 번째 이야기입니다 여기에는 사진이 들어갈 만큼 충분히 긴 본문 내용이 있습니다.\n\n마무리 인사.",
        })
        .mockResolvedValueOnce({
          candidates: [
            { content: { parts: [{ inlineData: { data: "IMG1", mimeType: "image/png" } }] } },
          ],
        })
        // 목표 이미지 개수(육아=2)만큼 부족분 슬롯 2개가 전부 시도되므로 두 번째 슬롯용
        // AI 생성 응답도 큐에 넣어준다.
        .mockResolvedValueOnce({
          candidates: [
            { content: { parts: [{ inlineData: { data: "IMG2", mimeType: "image/png" } }] } },
          ],
        })

      await generateNaverDraft({ ...mockPost, category: "육아" })

      expect(searchRealImagesMock).toHaveBeenCalled() // 이제 검색을 시도함
      expect(generateContentMock).toHaveBeenCalledTimes(3) // 텍스트 생성 + AI 이미지 생성 2회(부족분 슬롯 2개 전부 시도)
    })

    it("실사 스타일 카테고리(나들이/맛집)는 검색으로 다 못 채워도 AI로 대체하지 않고 그 자리를 비워둔다 (회귀 테스트)", async () => {
      process.env.LLM_API_KEY = "test-key"
      searchRealImagesMock.mockResolvedValueOnce([]) // 첫 슬롯 검색 실패
      generateContentMock.mockResolvedValueOnce({
        text: "안녕하세요.\n\n첫 번째 이야기입니다 여기에는 사진이 들어갈 만큼 충분히 긴 본문 내용이 있습니다.\n\n두 번째 이야기입니다 여기에도 사진이 들어갈 만큼 충분히 긴 본문 내용이 있습니다.\n\n마무리 인사.",
      })

      const { content: result } = await generateNaverDraft(mockPost) // category="맛집" (allowAiFallback=false)

      // 첫 슬롯은 검색 실패로 비워짐, 두 번째 슬롯만 삽입 시도 (generateContentMock은 텍스트 생성 1회만)
      expect(generateContentMock).toHaveBeenCalledTimes(1) // AI 이미지 생성 없음
      expect(searchRealImagesMock).toHaveBeenCalled() // 검색은 시도했음
      expect(result).toContain("첫 번째 이야기입니다")
      expect(result).not.toContain("[사진 원본") // 검색 실패한 이미지는 삽입되지 않음
    })

    it("라벨에 외관이 명시된 첨부 사진은 첫 본문 문단보다 앞에 독립 문단으로 배치되고 leadImageUrl로 반환된다", async () => {
      process.env.LLM_API_KEY = "test-key"
      generateContentMock.mockResolvedValueOnce({
        text: "안녕하세요.\n\n첫 번째 이야기입니다 여기에는 사진이 들어갈 만큼 충분히 긴 본문 내용이 있습니다.\n\n두 번째 이야기입니다 여기에도 사진이 들어갈 만큼 충분히 긴 본문 내용이 있습니다.\n\n마무리 인사.",
      })

      // 라벨이 의미 있는 텍스트("가게 외관")면 비전 호출 없이 라벨 자체로 외관 여부를
      // 판정하므로(EXTERIOR_LABEL_HINT), 이 테스트는 추가 vision mock 없이 결정론적으로 통과한다.
      // 대표(외관) 사진은 "메뉴판 ▼" 같은 소제목보다 먼저 나와야 자연스러우므로(실측 확인된
      // "메뉴판 아래 외관사진" 순서 오류), 본문 후보 문단에 끼어드는 대신 인사말 바로 다음
      // 독립된 문단으로 삽입된다 — 즉 첫 본문 문단보다도 앞에 위치해야 한다.
      const { content: result, leadImageUrl } = await generateNaverDraft({
        ...mockPost,
        contentAttachments: [
          { kind: "image", url: "https://s3.example.com/exterior.jpg", label: "가게 외관" },
        ],
      })

      const markerIndex = result.indexOf(
        "[사진 원본 - 위치 유지, 절대 수정/삭제/설명 창작 금지: https://s3.example.com/exterior.jpg]"
      )
      const firstParagraphIndex = result.indexOf("첫 번째 이야기입니다")
      const secondParagraphIndex = result.indexOf("두 번째 이야기입니다")

      expect(leadImageUrl).toBe("https://s3.example.com/exterior.jpg")
      expect(markerIndex).toBeGreaterThan(-1)
      expect(markerIndex).toBeLessThan(firstParagraphIndex) // 첫 본문 문단보다 앞
      expect(markerIndex).toBeLessThan(secondParagraphIndex)
    })

    it("인사말이 두 문단으로 쪼개져 나와도(훅 문구가 별도 문단) 대표 사진이 인사말 중간에 끼어들지 않는다 (회귀 테스트)", async () => {
      // 실측 확인된 사고: LLM이 "안녕하세요, 아기부리새예요.🙌"와 "가성비 넘치는 구성으로...
      // 지금 바로 시작합니닷 ✧⁺⸜₍ᐢ.𓂂.ᐢ₎⸝⁺✧" 훅 문구를 하나가 아니라 두 개의 별도 문단으로
      // 나눠 썼다. 이때 대표 사진이 이 둘 사이(인사말 문장 한가운데)에 끼어들거나, 훅
      // 문구가 있는 문단이 사진 후보로 오인돼 메뉴판 사진이 매장 정보 블록 위쪽에 잘못
      // 붙는 사고로 이어졌다.
      process.env.LLM_API_KEY = "test-key"
      generateContentMock.mockResolvedValueOnce({
        text: "안녕하세요, 아기부리새예요.🙌\n\n가성비 넘치는 구성으로 배부르게 먹고 온 신중동 오마카세, 미우치 지금 바로 시작합니닷 ✧⁺⸜₍ᐢ.𓂂.ᐢ₎⸝⁺✧\n\n> 주소 : 경기 부천시 원미구\n> 전화 : 0507-1344-8246\n\n메뉴판 ▼\n\n첫 번째 이야기입니다 여기에는 사진이 들어갈 만큼 충분히 긴 본문 내용이 있습니다.\n\n마무리 인사.",
      })

      const { content: result, leadImageUrl } = await generateNaverDraft({
        ...mockPost,
        contentAttachments: [
          { kind: "image", url: "https://s3.example.com/exterior.jpg", label: "가게 외관" },
          { kind: "image", url: "https://s3.example.com/menu.jpg", label: "메뉴판 사진" },
        ],
      })

      const greetingIndex = result.indexOf("안녕하세요, 아기부리새예요")
      const hookIndex = result.indexOf("가성비 넘치는 구성으로")
      const quoteIndex = result.indexOf("> 주소")
      const menuHeadingIndex = result.indexOf("메뉴판 ▼")
      const exteriorMarkerIndex = result.indexOf("https://s3.example.com/exterior.jpg")
      const menuMarkerIndex = result.indexOf("https://s3.example.com/menu.jpg")

      expect(leadImageUrl).toBe("https://s3.example.com/exterior.jpg")
      // 대표 사진은 인사말 두 문단(훅 문구 포함) 뒤, 매장정보 인용구·소제목보다 앞에 위치
      // (사용자 요청: 외관 사진 → 매장정보 순서)
      expect(exteriorMarkerIndex).toBeGreaterThan(hookIndex)
      expect(exteriorMarkerIndex).toBeLessThan(quoteIndex)
      expect(exteriorMarkerIndex).toBeLessThan(menuHeadingIndex)
      // 인사말 두 문단 사이(그리팅~훅) 어디에도 사진이 끼어들지 않는다
      expect(result.slice(greetingIndex, hookIndex)).not.toContain("[사진 원본")
      // 메뉴판 사진은 매장정보 인용구보다 앞이 아니라 "메뉴판 ▼" 소제목 뒤에 위치
      expect(menuMarkerIndex).toBeGreaterThan(menuHeadingIndex)
    })

    it("첨부 사진 중 메뉴판으로 판별된 사진은 '메뉴 ▼' 소제목 바로 다음 문단에 강제 배치된다 (회귀 테스트)", async () => {
      // 사용자 요청: 외관 사진뿐 아니라 메뉴판 사진도 반드시 포함시켜야 한다. 첨부에
      // 메뉴판 사진이 있으면 그걸 쓰고, 소제목("메뉴 ▼") 바로 다음 문단에 배치해야
      // 소제목과 사진이 자연스럽게 이어진다.
      process.env.LLM_API_KEY = "test-key"
      generateContentMock.mockResolvedValueOnce({
        text: "안녕하세요.\n\n메뉴 ▼\n\n오늘의 메뉴를 소개합니다 다양한 요리가 준비되어 있어요.\n\n마무리 인사.",
      })

      const { content: result } = await generateNaverDraft({
        ...mockPost,
        contentAttachments: [
          { kind: "image", url: "https://s3.example.com/menu.jpg", label: "메뉴판 사진" },
        ],
      })

      const menuHeadingIndex = result.indexOf("메뉴 ▼")
      const menuBodyIndex = result.indexOf("오늘의 메뉴를 소개합니다")
      const menuMarkerIndex = result.indexOf("https://s3.example.com/menu.jpg")

      expect(menuMarkerIndex).toBeGreaterThan(menuHeadingIndex)
      expect(menuMarkerIndex).toBeLessThan(menuBodyIndex) // 소제목 다음 첫 후보 문단(본문) 앞에 위치("사진 → 설명")
    })

    it("'메뉴판 ▼' 대신 다른 소제목 표현을 써서 메뉴 소제목을 못 찾아도, 메뉴판 사진이 인사말 근처(글 맨 위)에 붙지 않는다 (회귀 테스트)", async () => {
      // 실측 확인된 사고: LLM이 "메뉴판 ▼"이 아니라 "음식 사진 ▼" 같은 다른 표현을
      // 쓰면 MENU_HEADING_PATTERN이 매치되지 않고, 폴백이 picker.pick()으로 바로
      // 넘어가 candidates[0](=아직 인사말 흐름 안인 문단)을 집어 메뉴판 사진이 글
      // 맨 위에 붙어버렸다. 인사말+매장정보가 끝나는 지점(contentStartIndex) 이후의
      // 후보를 우선해야 한다.
      process.env.LLM_API_KEY = "test-key"
      generateContentMock.mockResolvedValueOnce({
        text: "안녕하세요.\n\n오늘은 이 가게에 다녀온 후기입니다 지금 바로 시작합니닷.\n\n> 주소 : 어딘가\n\n음식 사진 ▼\n\n첫 번째 이야기입니다 여기에는 사진이 들어갈 만큼 충분히 긴 본문 내용이 있습니다.\n\n마무리 인사.",
      })

      const { content: result } = await generateNaverDraft({
        ...mockPost,
        contentAttachments: [
          { kind: "image", url: "https://s3.example.com/menu.jpg", label: "메뉴판 사진" },
        ],
      })

      const greetingIndex = result.indexOf("오늘은 이 가게에")
      const quoteIndex = result.indexOf("> 주소")
      const menuMarkerIndex = result.indexOf("https://s3.example.com/menu.jpg")

      // 메뉴판 사진은 인사말/매장정보 블록보다 뒤에 위치해야 한다(글 맨 위에 붙지 않음)
      expect(menuMarkerIndex).toBeGreaterThan(greetingIndex)
      expect(menuMarkerIndex).toBeGreaterThan(quoteIndex)
    })

    it("첨부 사진 중 메뉴판이 없으면 findMenuImageViaSearch로 찾아 삽입한다 (회귀 테스트)", async () => {
      process.env.LLM_API_KEY = "test-key"
      searchRealImagesMock.mockImplementation(async (query: string) =>
        query.includes("메뉴판") ? ["https://search.example.com/menu.jpg"] : []
      )
      fetchMock.mockResolvedValue({
        ok: true,
        headers: { get: () => "image/jpeg" },
        arrayBuffer: async () => new ArrayBuffer(4),
      })
      generateContentMock.mockResolvedValueOnce({
        text: "안녕하세요.\n\n첫 번째 이야기입니다 여기에는 사진이 들어갈 만큼 충분히 긴 본문 내용이 있습니다.\n\n마무리 인사.",
      })
      // 메뉴판 검색 후보 검증 비전 호출: "예"
      generateContentMock.mockResolvedValue({ text: "예" })

      const { content: result } = await generateNaverDraft({
        ...mockPost,
        contentAttachments: [
          { kind: "image", url: "https://s3.example.com/food.jpg", label: "음식 사진" },
        ],
      })

      expect(searchRealImagesMock).toHaveBeenCalledWith("테스트 포스트 메뉴판", 5)
      expect(result).toContain(
        "[사진 원본 - 위치 유지, 절대 수정/삭제/설명 창작 금지: https://search.example.com/menu.jpg]"
      )
    })

    it("대표 사진 검색 시 지도 링크의 place ID로 확인된 실제 매장 사진을 상호명 텍스트 웹 검색보다 우선한다 (회귀 테스트)", async () => {
      // 실측 확인된 사고: 상호명/제목 텍스트로 웹 전체를 검색하면 동명의 다른 가게나
      // 전혀 무관한 사진(예: foodnjob.com의 낯선 사진)을 대표 사진으로 잘못 채택하는
      // 사고가 있었다. 사용자가 Notion 속성(지도 URL)으로 등록한 place ID가 있으면,
      // 그 ID로 실제 등록된 매장 사진만 후보로 검증해야 한다.
      process.env.LLM_API_KEY = "test-key"
      generateContentMock
        .mockResolvedValueOnce({
          text: "안녕하세요.\n\n첫 번째 이야기입니다 여기에는 사진이 들어갈 만큼 충분히 긴 본문 내용이 있습니다.\n\n두 번째 이야기입니다 여기에도 사진이 들어갈 만큼 충분히 긴 본문 내용이 있습니다.\n\n마무리 인사.",
        })
        .mockResolvedValueOnce({ text: "예" }) // place ID로 찾은 사진의 외관 판별
      fetchMock.mockResolvedValueOnce({
        ok: true,
        headers: { get: () => "image/jpeg" },
        arrayBuffer: async () => new ArrayBuffer(4),
      })
      fetchNaverPlacePhotosMock.mockResolvedValueOnce(["https://place.naver.com/verified-exterior.jpg"])

      const { leadImageUrl } = await generateNaverDraft({
        ...mockPost,
        contentAttachments: [
          { kind: "image", url: "https://s3.example.com/food.jpg", label: "음식 사진" },
          { kind: "link", url: "https://map.naver.com/p/entry/place/999999" },
        ],
      })

      expect(leadImageUrl).toBe("https://place.naver.com/verified-exterior.jpg")
      expect(fetchNaverPlacePhotosMock).toHaveBeenCalledWith("999999", 4)
      // STEP 3 부족분 채우기 검색(태그 기반 쿼리)은 별개로 시도될 수 있지만, 대표 사진
      // 전용 텍스트 검색("... 외관" 쿼리)만큼은 place ID 사진으로 대체돼 시도되지 않는다.
      expect(searchRealImagesMock).not.toHaveBeenCalledWith("테스트 포스트 외관", 5)
    })

    it("지도 링크가 없으면(place ID 없음) 대표 사진 검색은 기존처럼 상호명/제목 텍스트 웹 검색으로 폴백한다", async () => {
      process.env.LLM_API_KEY = "test-key"
      searchRealImagesMock.mockResolvedValueOnce([])
      generateContentMock.mockResolvedValueOnce({
        text: "안녕하세요.\n\n첫 번째 이야기입니다 여기에는 사진이 들어갈 만큼 충분히 긴 본문 내용이 있습니다.\n\n마무리 인사.",
      })

      await generateNaverDraft({
        ...mockPost,
        contentAttachments: [
          { kind: "image", url: "https://s3.example.com/food.jpg", label: "음식 사진" },
        ],
      })

      expect(fetchNaverPlacePhotosMock).not.toHaveBeenCalled()
      expect(searchRealImagesMock).toHaveBeenCalledWith("테스트 포스트 외관", 5)
    })

    it("리드로 뽑힌 첨부 사진은 별도 문단으로 빠지므로, 캡션 매칭에 실패한 다른 첨부 사진이 그 자리와 겹치지 않는다 (회귀 테스트)", async () => {
      process.env.LLM_API_KEY = "test-key"
      generateContentMock.mockResolvedValueOnce({
        text: "안녕하세요.\n\n첫 번째 이야기입니다 여기에는 사진이 들어갈 만큼 충분히 긴 본문 내용이 있습니다.\n\n두 번째 이야기입니다 여기에도 사진이 들어갈 만큼 충분히 긴 본문 내용이 있습니다.\n\n마무리 인사.",
      })

      // exterior.jpg는 라벨에 "외관"이 있어 결정론적으로 leadImageUrl이 되고, 본문 후보
      // 문단이 아니라 인사말 바로 다음 독립된 문단으로 삽입된다(메뉴판 등 소제목보다
      // 먼저 나와야 하므로). random.jpg는 캡션이 어느 문단과도 겹치지 않아 매칭에
      // 실패하고 picker 폴백으로 첫 번째 본문 후보 문단에 떨어지는데, 리드 사진이 더 이상
      // 그 문단을 점유하지 않으므로 겹칠 걱정 없이 배치된다.
      const { content: result, leadImageUrl } = await generateNaverDraft({
        ...mockPost,
        contentAttachments: [
          { kind: "image", url: "https://s3.example.com/exterior.jpg", label: "가게 외관" },
          { kind: "image", url: "https://s3.example.com/random.jpg", label: "전혀 상관없는 잡담" },
        ],
      })

      const greetingIndex = result.indexOf("안녕하세요.")
      const firstParagraphIndex = result.indexOf("첫 번째 이야기입니다")
      const exteriorMarkerIndex = result.indexOf("https://s3.example.com/exterior.jpg")
      const randomMarkerIndex = result.indexOf("https://s3.example.com/random.jpg")

      expect(leadImageUrl).toBe("https://s3.example.com/exterior.jpg")
      // 리드 사진은 인사말 다음, 첫 본문 문단보다 앞에 독립 문단으로 위치
      expect(exteriorMarkerIndex).toBeGreaterThan(greetingIndex)
      expect(exteriorMarkerIndex).toBeLessThan(firstParagraphIndex)
      // 매칭 실패한 사진도 전부 포함 불변식에 따라 본문 어딘가에 반드시 포함된다
      expect(randomMarkerIndex).toBeGreaterThan(-1)
    })

    it("다른 첨부 사진의 캡션이 실제로 겹치는 본문 문단에는, 더 이상 리드 사진과 충돌 없이 그대로 매칭된다 (회귀 테스트)", async () => {
      // 리드 사진이 더 이상 본문 후보 문단(candidates)을 점유하지 않고 별도 문단으로
      // 빠지므로, 다른 첨부 사진의 캡션이 진짜로 어떤 본문 문단과 겹치면(매칭 성공)
      // 그 문단에 그대로 배치돼야 한다 — 예전에는 리드가 candidates[0]을 차지해 이
      // 문단을 강제로 피해야 했지만 이제 그럴 필요가 없다.
      process.env.LLM_API_KEY = "test-key"
      generateContentMock.mockResolvedValueOnce({
        text: "안녕하세요.\n\n오늘은 우니초밥 먹으러 왔어요 정말 맛있었고 아주 신선하고 좋았습니다.\n\n디저트로 아이스크림도 나왔는데 부드럽고 좋았습니다.\n\n마무리 인사.",
      })

      const { content: result, leadImageUrl } = await generateNaverDraft({
        ...mockPost,
        contentAttachments: [
          { kind: "image", url: "https://s3.example.com/exterior.jpg", label: "가게 외관" },
          { kind: "image", url: "https://s3.example.com/uni.jpg", label: "우니초밥 클로즈업" },
        ],
      })

      const uniParagraphIndex = result.indexOf("오늘은 우니초밥")
      const dessertParagraphIndex = result.indexOf("디저트로 아이스크림")
      const exteriorMarkerIndex = result.indexOf("https://s3.example.com/exterior.jpg")
      const uniMarkerIndex = result.indexOf("https://s3.example.com/uni.jpg")

      expect(leadImageUrl).toBe("https://s3.example.com/exterior.jpg")
      // 리드 사진은 우니초밥 문단보다도 앞(인사말 바로 다음)에 위치
      expect(exteriorMarkerIndex).toBeLessThan(uniParagraphIndex)
      // 우니초밥 사진은 캡션이 진짜로 겹치는 그 문단 앞("사진 → 설명")에 정확히 매칭된다
      expect(uniMarkerIndex).toBeLessThan(uniParagraphIndex)
      expect(uniMarkerIndex).toBeLessThan(dessertParagraphIndex)
    })

    it("첨부 사진은 위치 순서가 아니라 캡션 키워드가 겹치는 문단에 매칭된다", async () => {
      process.env.LLM_API_KEY = "test-key"
      generateContentMock.mockResolvedValueOnce({
        text: "안녕하세요.\n\n우니초밥을 먼저 맛봤는데 신선하고 고소했다.\n\n디저트로 나온 티라미수도 인상 깊었다.\n\n마무리 인사.",
      })

      // 첨부 순서는 티라미수 → 우니초밥 이지만(=위치 기반이면 첫 자리는 우니초밥 문단을
      // 차지해야 함), 실제로는 캡션 키워드가 겹치는 문단으로 각각 배치되어야 한다.
      const { content: result } = await generateNaverDraft({
        ...mockPost,
        contentAttachments: [
          { kind: "image", url: "https://s3.example.com/tiramisu.jpg", label: "티라미수 디저트" },
          { kind: "image", url: "https://s3.example.com/uni.jpg", label: "우니초밥 클로즈업" },
        ],
      })

      const uniParagraphIndex = result.indexOf("우니초밥을 먼저")
      const dessertParagraphIndex = result.indexOf("디저트로 나온")
      const uniMarkerIndex = result.indexOf("https://s3.example.com/uni.jpg")
      const tiramisuMarkerIndex = result.indexOf("https://s3.example.com/tiramisu.jpg")

      // 우니초밥 사진 마커는 우니초밥 문단 앞("사진 → 설명"), 디저트 문단보다는 앞에 위치해야 한다
      expect(uniMarkerIndex).toBeLessThan(uniParagraphIndex)
      expect(uniMarkerIndex).toBeLessThan(dessertParagraphIndex)
      // 티라미수 사진 마커는 디저트 문단 자신의 앞에 붙는다(그 문단보다는 뒤가 아니라 바로 앞)
      expect(tiramisuMarkerIndex).toBeLessThan(dessertParagraphIndex)
    })

    it("캡션 매칭이 전부 실패해도(캡션끼리도 무관) 사진들이 서로 다른 후보 문단에 고르게 분산되고 특정 문단에 몰리지 않는다 (회귀 테스트)", async () => {
      // 실측 확인된 사고: "사진 개수만큼 문단을 나눠 쓰라"는 프롬프트 지시로 후보 문단이
      // 늘어난 상황에서, 매칭에 실패한 사진들의 폴백 위치가 고정된 균등 샘플링 배열을
      // 써서 일부 후보 문단은 사진을 아예 못 받고(여러 문단이 연달아 사진 없이 이어짐),
      // 다른 문단엔 여러 장이 몰리는 문제가 있었다. 캡션이 서로도 전혀 겹치지 않으면
      // (아래 각 사진 캡션이 공유 단어 없이 완전히 다른 동물 이름) groupSimilarImages가
      // 묶지 않으므로 다섯 사진이 다섯 개의 개별 그룹이 되고, 문단과도 무관해 매칭이
      // 전부 실패해도 폴백 분산으로 서로 다른 후보 문단에 1:1로 퍼져야 한다.
      process.env.LLM_API_KEY = "test-key"
      searchRealImagesMock.mockResolvedValueOnce([]) // 리드 사진 검색도 실패시켜 순수 분산 로직만 검증
      generateContentMock.mockResolvedValueOnce({
        text: "안녕하세요.\n\n첫 번째 문단 내용입니다 여기에는 사진이 들어갈 만큼 충분히 긴 내용이 있습니다.\n\n두 번째 문단 내용입니다 여기에도 사진이 들어갈 만큼 충분히 긴 내용이 있습니다.\n\n세 번째 문단 내용입니다 여기에도 사진이 들어갈 만큼 충분히 긴 내용이 있습니다.\n\n네 번째 문단 내용입니다 여기에도 사진이 들어갈 만큼 충분히 긴 내용이 있습니다.\n\n다섯 번째 문단 내용입니다 여기에도 사진이 들어갈 만큼 충분히 긴 내용이 있습니다.\n\n마무리 인사.",
      })

      const unrelatedLabels = ["고양이", "강아지", "앵무새", "금붕어", "토끼"]
      const { content: result } = await generateNaverDraft({
        ...mockPost,
        contentAttachments: [1, 2, 3, 4, 5].map((n) => ({
          kind: "image" as const,
          url: `https://s3.example.com/${n}.jpg`,
          label: unrelatedLabels[n - 1],
        })),
      })

      const paragraphLabels = ["첫 번째 문단", "두 번째 문단", "세 번째 문단", "네 번째 문단", "다섯 번째 문단"]
      const paragraphPositions = paragraphLabels.map((label) => result.indexOf(label))
      const markerPositions = [1, 2, 3, 4, 5].map((n) =>
        result.indexOf(`https://s3.example.com/${n}.jpg`)
      )

      // 각 마커는 "사진 → 설명" 순서로 자기 문단의 텍스트보다 앞에 붙으므로, 마커
      // 바로 다음에 오는(=시작 위치가 마커보다 뒤인) 첫 후보 문단이 그 마커가 속한
      // 구간이다. 다섯 마커가 각기 다른 구간(0~4)에 하나씩 배정됐는지 확인한다.
      const sectionOf = (pos: number) => paragraphPositions.findIndex((start) => pos < start)
      const sections = markerPositions.map(sectionOf)

      expect(sections.every((s) => s >= 0)).toBe(true)
      expect(new Set(sections).size).toBe(5) // 다섯 마커가 다섯 개의 서로 다른 구간에 위치
    })

    it("캡션 키워드가 겹치는 사진끼리는(전체요리/초밥/디저트처럼) 같은 문단에 묶여서 배치된다 (회귀 테스트)", async () => {
      // 사용자 요청: "모든 문단마다 억지로 사진을 끼워넣지 말고, 전체요리/메인요리(초밥)/
      // 디저트처럼 비슷한 사진은 묶어서 올려달라." 초밥 클로즈업 두 장은 캡션에 공통
      // 키워드("초밥")가 있으므로 하나의 문단에 함께 배치되고, 무관한 디저트 사진은
      // 다른 문단에 홀로 배치돼야 한다.
      process.env.LLM_API_KEY = "test-key"
      generateContentMock.mockResolvedValueOnce({
        text: "안녕하세요.\n\n첫 번째 이야기입니다 여기에는 사진이 들어갈 만큼 충분히 긴 본문 내용이 있습니다.\n\n오늘은 초밥을 먹었는데 정말 신선하고 맛있었습니다.\n\n디저트도 나왔는데 부드럽고 좋았습니다.\n\n마무리 인사.",
      })

      const { content: result } = await generateNaverDraft({
        ...mockPost,
        contentAttachments: [
          { kind: "image", url: "https://s3.example.com/sushi-a.jpg", label: "초밥 클로즈업" },
          { kind: "image", url: "https://s3.example.com/sushi-b.jpg", label: "초밥 접시 전체" },
          { kind: "image", url: "https://s3.example.com/dessert.jpg", label: "아이스크림 디저트" },
        ],
      })

      const sushiParagraphIndex = result.indexOf("오늘은 초밥을 먹었는데")
      const dessertParagraphIndex = result.indexOf("디저트도 나왔는데")
      const sushiAIndex = result.indexOf("https://s3.example.com/sushi-a.jpg")
      const sushiBIndex = result.indexOf("https://s3.example.com/sushi-b.jpg")
      const dessertMarkerIndex = result.indexOf("https://s3.example.com/dessert.jpg")

      // 초밥 두 장은 같은(초밥) 문단 바로 앞("사진 → 설명")에, 디저트 문단이 시작되기 전에 함께 위치한다
      expect(sushiAIndex).toBeLessThan(sushiParagraphIndex)
      expect(sushiBIndex).toBeLessThan(sushiParagraphIndex)
      expect(sushiAIndex).toBeLessThan(dessertParagraphIndex)
      expect(sushiBIndex).toBeLessThan(dessertParagraphIndex)
      // 디저트 사진은 초밥 사진들과 묶이지 않고 디저트 문단 자신의 바로 앞에 별도로 위치한다
      expect(dessertMarkerIndex).toBeLessThan(dessertParagraphIndex)
    })

    it("한 문단에 사진이 몰릴 수 있는 같은 종류의 사진(초밥 4장)이 있어도 한 문단에 3장 이상 쌓이지 않는다 (회귀 테스트)", async () => {
      // 실측 확인된 사고: 캡션이 겹치는 사진을 무제한으로 그룹핑해 한 문단에 몰아
      // 배치하던 예전 방식은 초밥 사진 8장이 한 문단에 통째로 쌓이는 사고로 이어졌다.
      // "순서 상관없이 내용이 맞는 문단에 매칭해달라"는 요청에 따라 상한(문단당
      // 2장)을 두었으므로, 같은 종류 사진이 상한보다 많아도(4장) 한 문단에 2장까지만
      // 묶이고 나머지는 다른 문단으로 분산되어야 한다.
      process.env.LLM_API_KEY = "test-key"
      generateContentMock.mockResolvedValueOnce({
        text: "안녕하세요.\n\n매장 내부는 아늑하고 조용한 느낌이었다 전체적으로 깔끔했음.\n\n오늘은 초밥을 먹었는데 정말 신선하고 맛있었습니다.\n\n마무리 인사.",
      })

      const { content: result } = await generateNaverDraft({
        ...mockPost,
        contentAttachments: [
          { kind: "image", url: "https://s3.example.com/sushi1.jpg", label: "초밥 클로즈업" },
          { kind: "image", url: "https://s3.example.com/sushi2.jpg", label: "초밥 접시" },
          { kind: "image", url: "https://s3.example.com/sushi3.jpg", label: "초밥 사진 모음" },
          { kind: "image", url: "https://s3.example.com/sushi4.jpg", label: "초밥 마지막 컷" },
        ],
      })

      // 전부 포함 불변식: 네 장 모두 본문 어딘가에 반드시 포함된다
      ;["sushi1", "sushi2", "sushi3", "sushi4"].forEach((name) => {
        expect(result).toContain(`https://s3.example.com/${name}.jpg`)
      })

      // 사진 마커가 연달아 몰린 최대 길이(같은 문단 앞에 쌓인 사진 수)가 상한(2장)을
      // 넘지 않는다 — 8장이 한 문단에 쌓이던 사고의 재발 방지 핵심 검증.
      const chunks = result.split("\n\n")
      let maxConsecutiveMarkers = 0
      let current = 0
      for (const chunk of chunks) {
        if (chunk.trim().startsWith("[사진 원본")) {
          current++
          maxConsecutiveMarkers = Math.max(maxConsecutiveMarkers, current)
        } else {
          current = 0
        }
      }
      expect(maxConsecutiveMarkers).toBeLessThanOrEqual(2)

      // 캡션과 실제로 겹치는 "초밥" 문단에는 적어도 2장(상한만큼)이 내용 매칭으로
      // 정확히 배치된다.
      const sushiParagraphIndex = result.indexOf("오늘은 초밥을 먹었는데")
      const matchedNearSushi = ["sushi1", "sushi2", "sushi3", "sushi4"].filter(
        (name) => result.indexOf(`https://s3.example.com/${name}.jpg`) < sushiParagraphIndex
      )
      expect(matchedNearSushi.length).toBeGreaterThanOrEqual(2)
    })

    it("첨부 순서와 문단 순서가 뒤바뀌어도(나중 사진이 앞쪽 문단과, 먼저 온 사진이 뒤쪽 문단과 매칭) 내용 기준으로 정확히 배치된다 (순서 무시 정책 검증)", async () => {
      // "순서 상관없이 글과 매칭되게 맵핑해달라"는 요청 검증: 첨부 순서상 두 번째로
      // 온 사진("사시미")이 실제로는 본문 앞쪽 문단을 설명하고, 첨부 순서상 첫 번째로
      // 온 사진("초밥")은 본문 뒤쪽 문단을 설명하는 뒤바뀐 상황에서도, 순서가 아니라
      // 내용(캡션 겹침)을 기준으로 각자 올바른 문단에 배치되어야 한다.
      process.env.LLM_API_KEY = "test-key"
      generateContentMock.mockResolvedValueOnce({
        text: "안녕하세요.\n\n먼저 신선한 사시미가 나왔는데 훌륭했다.\n\n이어서 다양한 초밥이 나왔는데 알찼다.\n\n마무리 인사.",
      })

      const { content: result } = await generateNaverDraft({
        ...mockPost,
        contentAttachments: [
          // 첨부 순서상 첫 번째지만, 내용상으로는 본문 "뒤쪽" 문단(초밥)에 어울린다.
          { kind: "image", url: "https://s3.example.com/sushi.jpg", label: "초밥 클로즈업" },
          // 첨부 순서상 두 번째지만, 내용상으로는 본문 "앞쪽" 문단(사시미)에 어울린다.
          { kind: "image", url: "https://s3.example.com/sashimi.jpg", label: "사시미 클로즈업" },
        ],
      })

      const sashimiMarkerIndex = result.indexOf("https://s3.example.com/sashimi.jpg")
      const sashimiParagraphIndex = result.indexOf("먼저 신선한 사시미가")
      const sushiMarkerIndex = result.indexOf("https://s3.example.com/sushi.jpg")
      const sushiParagraphIndex = result.indexOf("이어서 다양한 초밥이")

      // 사시미 사진은 첨부 순서상 뒤(2번째)여도 사시미 문단 바로 앞에 위치한다.
      expect(sashimiMarkerIndex).toBeGreaterThan(-1)
      expect(sashimiMarkerIndex).toBeLessThan(sashimiParagraphIndex)
      // 초밥 사진은 첨부 순서상 앞(1번째)이어도 초밥 문단 바로 앞(=사시미 문단보다 뒤)에 위치한다.
      expect(sushiMarkerIndex).toBeGreaterThan(-1)
      expect(sushiMarkerIndex).toBeLessThan(sushiParagraphIndex)
      expect(sushiMarkerIndex).toBeGreaterThan(sashimiParagraphIndex)
    })

    it("본문 어디에도 언급되지 않아 매칭에 실패한 음식 사진이 '매장 내부' 잡담 구간에는 떨어지지 않는다 (회귀 테스트)", async () => {
      // 실측 확인된 사고: 캡션이 문단 텍스트와 겹치지 않고(본문에 아예 언급 안 된 코스)
      // 형제 그룹도 없는 사진은 위치 기반 폴백(spaced-gap picker)이 아무 빈 자리나
      // 고르는데, 하필 "매장 내부" 소제목 구간(분위기/인테리어 잡담이라 음식 사진과
      // 전혀 안 어울림)에 떨어졌다("생선구이" 사진이 매장 내부 잡담 문단에 배치됨).
      process.env.LLM_API_KEY = "test-key"
      generateContentMock.mockResolvedValueOnce({
        text: "안녕하세요.\n\n매장 내부 ▼\n\n분위기가 아늑하고 좋았다 조명도 은은해서 마음에 들었음.\n\n사진으로 다 담지 못한 게 아쉬울 정도임.\n\n메뉴판 ▼\n\n다양한 메뉴가 알차게 구성되어 있었다.\n\n마무리 인사.",
      })

      const { content: result } = await generateNaverDraft({
        ...mockPost,
        contentAttachments: [
          { kind: "image", url: "https://s3.example.com/grilled-fish.jpg", label: "생선구이 클로즈업" },
        ],
      })

      const interiorHeadingIndex = result.indexOf("매장 내부 ▼")
      const menuHeadingIndex = result.indexOf("메뉴판 ▼")
      const interiorSection = result.slice(interiorHeadingIndex, menuHeadingIndex)

      expect(interiorSection).not.toContain("[사진 원본")
      // 전부 포함 불변식: 매칭 실패해도 본문 어딘가에는 반드시 포함된다
      expect(result).toContain("https://s3.example.com/grilled-fish.jpg")
    })

    it("'메뉴판 ▼'이 '매장 내부 ▼'보다 먼저 나오고 그 뒤로 다른 소제목이 없어도 본문 전체가 통째로 제외되지 않는다 (회귀 테스트)", async () => {
      // 실측 확인된 심각한 사고: "매장 내부 ▼" 다음에 다른 소제목("▼"로 끝나는 문단)이
      // "위치는 요기 ▼"(마무리 지도 마커)까지 전혀 없는 구조가 나오면, 이전 수정이
      // "다음 소제목"을 마무리 직전 줄로 오인해 본문 전체(수십 개 문단)를 나머지 첨부
      // 사진 배치 후보에서 통째로 제외해버렸다. 그 결과 사진 전부가 도입부 근처 한
      // 문단에 몰렸다. "매장 내부" 다음에 실제 소제목이 없으면 최대 3문단만 제외하고,
      // 그 뒤 본문(초밥/참치 등 실제 음식 문단)은 정상적으로 후보에 남아있어야 한다.
      process.env.LLM_API_KEY = "test-key"
      generateContentMock.mockResolvedValueOnce({
        text: "안녕하세요.\n\n메뉴판 ▼\n\n매장 내부 ▼\n\n분위기가 아늑하고 좋았다 조명도 은은해서 마음에 들었음.\n\n오늘은 초밥을 먹었는데 정말 신선하고 맛있었습니다.\n\n디저트도 나왔는데 부드럽고 좋았습니다.\n\n마무리 인사.",
      })

      const { content: result } = await generateNaverDraft({
        ...mockPost,
        contentAttachments: [
          { kind: "image", url: "https://s3.example.com/sushi.jpg", label: "초밥 클로즈업" },
        ],
      })

      const sushiParagraphIndex = result.indexOf("오늘은 초밥을 먹었는데")
      const dessertParagraphIndex = result.indexOf("디저트도 나왔는데")

      // 초밥 사진은 여전히 "초밥" 문단 바로 앞("사진 → 설명")에 정확히 매칭돼야 한다(본문 전체가 제외되지 않았다는 증거)
      const sushiMarkerIndex = result.indexOf("https://s3.example.com/sushi.jpg")
      expect(sushiMarkerIndex).toBeLessThan(sushiParagraphIndex)
      expect(sushiMarkerIndex).toBeLessThan(dessertParagraphIndex)
      // "매장 내부" 문단 자체(청크)에는 여전히 사진이 끼어들지 않는다
      const interiorChunk = result.split("\n\n").find((p) => p.startsWith("분위기가 아늑하고"))
      expect(interiorChunk).not.toContain("[사진 원본")
    })

    it("'메뉴판 ▼' 바로 뒤에 '매장 내부 ▼'가 이어져도, 메뉴판 사진이 매장 내부 잡담 문단에 붙지 않는다 (회귀 테스트)", async () => {
      // 실측 확인된 사고: findCandidateAfterHeading이 "메뉴판 ▼" 소제목을 찾은 뒤 그
      // "다음 후보 문단"을 무조건 반환했는데, 그 사이에 "매장 내부 ▼"라는 다른
      // 소제목이 끼어 있으면 그 후보는 사실 매장 내부 섹션 소속(분위기 잡담)이었다.
      // 소제목 사이에 다른 소제목이 끼어 있으면 그 구간을 건너뛰어야 한다.
      process.env.LLM_API_KEY = "test-key"
      generateContentMock.mockResolvedValueOnce({
        text: "안녕하세요.\n\n메뉴판 ▼\n\n매장 내부 ▼\n\n분위기가 아늑하고 좋았다 조명도 은은해서 마음에 들었음.\n\n대화 나누기 편한 조용한 분위기였다.\n\n오늘은 초밥을 먹었는데 정말 신선하고 맛있었습니다.\n\n마무리 인사.",
      })

      const { content: result } = await generateNaverDraft({
        ...mockPost,
        contentAttachments: [
          { kind: "image", url: "https://s3.example.com/menu.jpg", label: "메뉴판 사진" },
        ],
      })

      const interiorParagraphIndex = result.indexOf("분위기가 아늑하고")
      const sushiParagraphIndex = result.indexOf("오늘은 초밥을 먹었는데")
      const interiorSection = result.slice(interiorParagraphIndex, sushiParagraphIndex)

      expect(interiorSection).not.toContain("[사진 원본")
      // 전부 포함 불변식: 메뉴판 사진은 매장 내부 구간이 아닌 다른 곳에 반드시 포함된다
      expect(result).toContain("https://s3.example.com/menu.jpg")
    })

    it("분위기 잡담이 소제목보다 먼저 나오고 소제목 바로 다음에 실제 음식 문단이 이어지는 구조에서도, 메뉴판 사진이 잡담 문단이 아니라 음식 문단 쪽에 배치된다 (회귀 테스트)", async () => {
      // 실측 확인된 사고: "매장 내부 ▼" 소제목 위치를 기준으로 "그 다음 N개 문단을
      // 잡담으로 간주"하던 이전 로직은, LLM이 잡담을 소제목보다 먼저 쓰고 소제목
      // 바로 다음엔 곧장 음식 얘기를 시작하는 구조에서는 정반대로 작동했다 — 진짜
      // 잡담 문단(소제목 이전)은 걸러내지 못하고, 소제목 다음의 진짜 음식 문단(계란찜)
      // 을 오히려 "잡담"으로 오인해 제외해버렸다. 이제는 위치가 아니라 "분위기"/
      // "시끌벅적" 같은 내용 자체로 잡담을 감지하므로, 소제목 순서와 무관하게 항상
      // 정확해야 한다.
      process.env.LLM_API_KEY = "test-key"
      generateContentMock.mockResolvedValueOnce({
        text: "안녕하세요.\n\n간만에 남편이랑 놀러 갔는데 생각했던 것과 달리 분위기가 시끌벅적해서 놀랐다.\n\n여기는 조용히 대화하기보다는 친구랑 오기 좋은 분위기인 듯하다.\n\n메뉴판 ▼\n\n매장 내부 ▼\n\n처음 시작은 상큼한 샐러드랑 보들보들한 계란찜이 나온다.\n\n마무리 인사.",
      })

      const { content: result } = await generateNaverDraft({
        ...mockPost,
        contentAttachments: [
          { kind: "image", url: "https://s3.example.com/menu.jpg", label: "메뉴판 사진" },
        ],
      })

      const atmosphereIndex = result.indexOf("간만에 남편이랑")
      const menuHeadingIndex = result.indexOf("메뉴판 ▼")
      const atmosphereSection = result.slice(atmosphereIndex, menuHeadingIndex)

      // 잡담 문단(소제목 이전) 구간에는 메뉴판 사진이 붙지 않는다 — "메뉴판 ▼" 바로
      // 다음에 다른 소제목("매장 내부 ▼")이 곧장 이어져 다음 후보 검색이 막히면,
      // 메뉴판 사진은 소제목 자신에 직접 붙는다(전혀 무관한 먼 문단으로 새지 않음).
      expect(atmosphereSection).not.toContain("[사진 원본")
      const menuMarkerIndex = result.indexOf("https://s3.example.com/menu.jpg")
      expect(menuMarkerIndex).toBeGreaterThan(menuHeadingIndex)
    })

    it("'매장 내부' 소제목 구간 바로 다음 문단이라도, 캡션이 실제로 겹치면(계란찜 등) 정상적으로 매칭된다 (회귀 테스트)", async () => {
      // 실측 확인된 사고: "매장 내부" 구간을 나머지 첨부 사진의 실제 매칭 후보에서도
      // 통째로 미리 빼버려서, 계란찜 사진처럼 정확히 그 구간 바로 다음 문단과 캡션이
      // 겹치는 진짜 매칭까지 함께 사라졌다("초반부 샐러드/계란찜 사진 누락" 신고). 매장
      // 내부 구간 제외는 캡션 매칭에 실패한 사진의 위치 기반 폴백에서만 적용해야 한다.
      process.env.LLM_API_KEY = "test-key"
      generateContentMock.mockResolvedValueOnce({
        text: "안녕하세요.\n\n매장 내부 ▼\n\n분위기가 아늑하고 좋았다 조명도 은은해서 마음에 들었음.\n\n대화 나누기 편한 느낌이었다 조용한 편임.\n\n처음 시작은 상큼한 샐러드랑 보들보들한 계란찜이 나온다.\n\n마무리 인사.",
      })

      const { content: result } = await generateNaverDraft({
        ...mockPost,
        contentAttachments: [
          { kind: "image", url: "https://s3.example.com/jeranjjim.jpg", label: "계란찜 클로즈업" },
        ],
      })

      const jeranParagraphIndex = result.indexOf("처음 시작은 상큼한")
      const jeranMarkerIndex = result.indexOf("https://s3.example.com/jeranjjim.jpg")

      // 계란찜 사진은 매장 내부 구간 바로 다음이라도 실제 캡션이 겹치는 문단 바로 앞("사진 → 설명")에 정확히 매칭된다
      expect(jeranMarkerIndex).toBeLessThan(jeranParagraphIndex)
    })

    it("'매장 내부 ▼' 소제목 없이 '인테리어'라는 단어로만 잡담을 이어 써도, 그 문단에는 사진이 배정되지 않는다 (회귀 테스트)", async () => {
      // 실측 확인된 사고: "매장 내부 ▼" 소제목 없이 "내부로 들어오면... 세련된
      // 인테리어가 반겨줌" 식으로 잡담을 본문에 바로 이어 쓴 경우,
      // ATMOSPHERE_COMMENT_PATTERN이 "분위기"라는 단어 자체는 못 찾아 이 문단을
      // 후보에서 제외하지 못했고, 그 결과 이 문단에 엉뚱한 음식 사진이 붙었다
      // ("내부 분위기를 설명하다 갑자기 음식 사진이 첨부됨" 신고).
      // 이 문단이 유일한 후보 문단이 되도록 다른 후보 문단은 두지 않는다 — 인테리어
      // 잡담 문단이 candidates에서 제대로 제외되면 유효한 후보가 0개가 되어 사진이
      // 아예 삽입되지 않고(전부 포함 불변식보다 "엉뚱한 문단에 붙임 방지"가 우선), 만약
      // 제외에 실패하면(버그) 이 문단에 사진이 붙어 마커가 나타난다 — 두 결과가 명확히
      // 구분되므로 "사진 → 설명"(prepend)이냐 append냐로 인한 위치 모호성 없이 검증할 수 있다.
      process.env.LLM_API_KEY = "test-key"
      generateContentMock.mockResolvedValueOnce({
        text: "안녕하세요.\n\n내부로 들어오면 외관이랑은 또 다르게 엄청 세련된 인테리어가 반겨줌.ㅎㅎㅎ\n\n마무리 인사.",
      })

      const { content: result } = await generateNaverDraft({
        ...mockPost,
        contentAttachments: [
          { kind: "image", url: "https://s3.example.com/pasta.jpg", label: "파스타 사진" },
        ],
      })

      expect(result).not.toContain("[사진 원본")
    })

    it("'[참고링크]' 대괄호 없이 맨 URL만 남긴 지도 문단에는 사진이 끼어들지 않는다 (회귀 테스트)", async () => {
      // 실측 확인된 사고: LLM이 "[참고링크 - ...]" 마커 형식 없이 URL을 맨 텍스트로
      // 남기면("위치는 요기 ▼\nhttps://map.naver.com/...") 대괄호 마커 검사를 통과해
      // 일반 후보 문단으로 오인되고, 그 문단 뒤에 첨부 사진이 끼어드는 사고로 이어졌다
      // ("위치는 요기 이후 이미지 첨부 오류").
      process.env.LLM_API_KEY = "test-key"
      generateContentMock.mockResolvedValueOnce({
        text: "안녕하세요.\n\n첫 번째 이야기입니다 여기에는 사진이 들어갈 만큼 충분히 긴 본문 내용이 있습니다.\n\n위치는 요기 ▼\nhttps://map.naver.com/p/entry/place/1377140070\n\n그럼 다들 맛있는 하루 보내세요.",
      })

      const { content: result } = await generateNaverDraft({
        ...mockPost,
        contentAttachments: [
          { kind: "image", url: "https://s3.example.com/random.jpg", label: "전혀 상관없는 잡담" },
        ],
      })

      const mapParagraphIndex = result.indexOf("위치는 요기 ▼")
      const closingIndex = result.indexOf("그럼 다들 맛있는 하루")
      const mapSection = result.slice(mapParagraphIndex, closingIndex)

      expect(mapSection).not.toContain("[사진 원본")
    })

    it("인사말이 세 문단으로 쪼개져도(훅 문구가 세 번째 문단) 대표 사진이 인사말 중간에 끼어들지 않는다 (회귀 테스트)", async () => {
      // 실측 확인된 사고: "안녕하세요.." / "가성비 넘치는 구성으로.." / "간만에
      // 남편이랑.. 시작합니닷"처럼 인사말이 두 문단이 아니라 세 문단으로 쪼개지자,
      // 문단[1]만 검사하던 이전 수정이 훅 문구를 놓쳐 대표 사진이 인사말 두 번째
      // 문단과 세 번째 문단 사이에 끼어들었다.
      process.env.LLM_API_KEY = "test-key"
      generateContentMock.mockResolvedValueOnce({
        text: "안녕하세요.\n\n가성비 넘치는 구성으로 배 터지게 먹고 온 부천 오마카세!\n\n간만에 남편이랑 오붓하게 외식하러 갔다 온 후기 지금 바로 시작합니닷 ✧⁺⸜₍ᐢ.𓂂.ᐢ₎⸝⁺✧\n\n첫 번째 이야기입니다 여기에는 사진이 들어갈 만큼 충분히 긴 본문 내용이 있습니다.\n\n마무리 인사.",
      })

      const { content: result, leadImageUrl } = await generateNaverDraft({
        ...mockPost,
        contentAttachments: [
          { kind: "image", url: "https://s3.example.com/exterior.jpg", label: "가게 외관" },
        ],
      })

      const secondGreetingIndex = result.indexOf("가성비 넘치는 구성으로")
      const thirdGreetingIndex = result.indexOf("간만에 남편이랑")
      const firstParagraphIndex = result.indexOf("첫 번째 이야기입니다")
      const exteriorMarkerIndex = result.indexOf("https://s3.example.com/exterior.jpg")

      expect(leadImageUrl).toBe("https://s3.example.com/exterior.jpg")
      // 인사말 세 문단 사이 어디에도 사진이 끼어들지 않는다
      expect(result.slice(secondGreetingIndex, thirdGreetingIndex)).not.toContain("[사진 원본")
      // 대표 사진은 인사말 세 문단이 모두 끝난 뒤, 첫 본문 문단보다 앞에 위치
      expect(exteriorMarkerIndex).toBeGreaterThan(thirdGreetingIndex)
      expect(exteriorMarkerIndex).toBeLessThan(firstParagraphIndex)
    })

    it("첨부 사진이 많아도 도입부(첫 문단)와 마무리(끝 문단)에는 억지로 사진을 채우지 않는다 (회귀 테스트)", async () => {
      // 사용자 요청: "초반과 후반은 사진 밀도 규칙을 따를 필요 없다." getVisualParagraphCandidates가
      // 이미 문서의 맨 첫/맨 끝 문단은 후보에서 제외하므로, 그 두 문단에는 어떤 경로로도
      // 사진 마커가 붙지 않아야 한다(대표/메뉴판 사진도 첫 문단이 아니라 별도 삽입 문단에
      // 붙는다).
      process.env.LLM_API_KEY = "test-key"
      generateContentMock.mockResolvedValueOnce({
        text: "안녕하세요, 오늘 후기를 시작합니다.\n\n첫 번째 이야기입니다 여기에는 사진이 들어갈 만큼 충분히 긴 본문 내용이 있습니다.\n\n두 번째 이야기입니다 여기에도 사진이 들어갈 만큼 충분히 긴 본문 내용이 있습니다.\n\n세 번째 이야기입니다 여기에도 사진이 들어갈 만큼 충분히 긴 본문 내용이 있습니다.\n\n네 번째 이야기입니다 여기에도 사진이 들어갈 만큼 충분히 긴 본문 내용이 있습니다.\n\n오늘 방문은 여기까지이고 다음에 또 오겠습니다.",
      })

      const { content: result } = await generateNaverDraft({
        ...mockPost,
        contentAttachments: [1, 2, 3, 4].map((n) => ({
          kind: "image" as const,
          url: `https://s3.example.com/${n}.jpg`,
          label: `잡담사진${n}`,
        })),
      })

      const lastParagraphStart = result.indexOf("오늘 방문은 여기까지이고")

      // "사진 → 설명" 순서라 첫 후보 문단의 마커는 그 문단 텍스트보다 앞(=인사말 문단
      // 바로 뒤)에 위치하므로, 인사말 문단 자체(청크)만 따로 떼어 검사해야 한다.
      const openingText = result.split("\n\n")[0]
      const closingText = result.slice(lastParagraphStart)

      expect(openingText).not.toContain("[사진 원본")
      expect(closingText).not.toContain("[사진 원본")
    })

    it("후보 문단이 충분히 많으면 도입부/마무리 쪽 후보 문단 한두 개는 건너뛰고 중반부에만 배치한다 (회귀 테스트)", async () => {
      // trimHeadAndTail: 후보가 10개면 앞/뒤 각 1개(floor(10*0.15))씩 제외한 중반부만 쓴다.
      // 첫 문단(P1)과 마지막 문단(P10)은 이미 candidates에는 들어있지만(순수 첫/끝
      // 문단이 아니므로), 밀도 규칙 완화 대상인 "도입부/마무리 쪽"이라 사진이 붙지
      // 않아야 한다.
      process.env.LLM_API_KEY = "test-key"
      const bodyParagraphs = Array.from(
        { length: 10 },
        (_, i) => `P${i + 1} 문단 내용입니다 여기에는 사진이 들어갈 만큼 충분히 긴 내용이 있습니다.`
      ).join("\n\n")
      generateContentMock.mockResolvedValueOnce({
        text: `안녕하세요.\n\n${bodyParagraphs}\n\n마무리 인사.`,
      })

      const unrelatedLabels = ["고양이", "강아지", "앵무새", "금붕어", "토끼", "다람쥐", "거북이", "햄스터"]
      const { content: result } = await generateNaverDraft({
        ...mockPost,
        contentAttachments: unrelatedLabels.map((label, i) => ({
          kind: "image" as const,
          url: `https://s3.example.com/${i + 1}.jpg`,
          label,
        })),
      })

      const p10Start = result.indexOf("P10 문단")
      const closingStart = result.indexOf("마무리 인사")

      // "사진 → 설명" 순서라 P2용 마커(있다면)는 P1 문단이 끝나는 지점(P2 텍스트 바로
      // 앞)에 붙으므로, P1 자체에 마커가 붙었는지는 P1 청크 하나만 떼어 검사해야 한다.
      const p1Section = result.split("\n\n").find((p) => p.startsWith("P1 문단"))!
      const p10Section = result.slice(p10Start, closingStart) // P10만

      expect(p1Section).not.toContain("[사진 원본")
      expect(p10Section).not.toContain("[사진 원본")
      // 전부 포함 불변식: 중반부(P2~P9)에는 여덟 장이 모두 빠짐없이 포함된다
      unrelatedLabels.forEach((_, i) => {
        expect(result).toContain(`https://s3.example.com/${i + 1}.jpg`)
      })
    })

    it("캡션 매칭이 초반 문단에 몰려도, 매칭 실패한 사진이 이미 매칭된 문단에 겹쳐 쌓이지 않고 아직 빈 문단으로 흩어진다 (회귀 테스트)", async () => {
      // 실측 확인된 사고: 실제 키워드 매칭(초밥/참치처럼 구체적 음식명이 있는 문단)이
      // 초반~중반에 몰리고, 매칭에 실패한 사진의 폴백이 "최소 사용, 동률이면 앞자리"
      // 방식이라 이미 매칭으로 사진이 붙은 문단을 "안 쓴 문단"으로 오인해 같은 자리에
      // 또 쌓아버렸다(한 문단에 4장 이상, 마무리 직전 문단은 끝까지 사진 없음 →
      // "마지막에 글 비중이 너무 높다" 신고로 이어짐). 매칭 실패한 사진은 이미 매칭된
      // 문단(초밥/참치)이 아니라 아직 비어있는 다른 문단에 배치돼야 한다.
      process.env.LLM_API_KEY = "test-key"
      generateContentMock.mockResolvedValueOnce({
        text: "안녕하세요.\n\n초밥이 정말 신선하고 맛있었다 다음에도 또 먹고 싶을 정도.\n\n참치도 나왔는데 부드럽고 고소해서 좋았다.\n\n그 외에도 다양한 코스 요리가 알차게 나왔다.\n\n계절 채소도 신선하게 곁들여져 있었다.\n\n마무리 인사.",
      })

      const { content: result } = await generateNaverDraft({
        ...mockPost,
        contentAttachments: [
          { kind: "image", url: "https://s3.example.com/sushi.jpg", label: "초밥 클로즈업" },
          { kind: "image", url: "https://s3.example.com/tuna.jpg", label: "참치 사진" },
          { kind: "image", url: "https://s3.example.com/random.jpg", label: "전혀 상관없는 잡담" },
        ],
      })

      const sushiParagraphIndex = result.indexOf("초밥이 정말 신선하고")
      const tunaParagraphIndex = result.indexOf("참치도 나왔는데")
      const thirdParagraphIndex = result.indexOf("그 외에도 다양한")
      const sushiMarkerIndex = result.indexOf("https://s3.example.com/sushi.jpg")
      const tunaMarkerIndex = result.indexOf("https://s3.example.com/tuna.jpg")
      const randomMarkerIndex = result.indexOf("https://s3.example.com/random.jpg")

      // 초밥/참치 사진은 각자의 문단 바로 앞("사진 → 설명")에 정확히 매칭된다
      expect(sushiMarkerIndex).toBeLessThan(sushiParagraphIndex)
      expect(sushiMarkerIndex).toBeLessThan(tunaParagraphIndex)
      expect(tunaMarkerIndex).toBeLessThan(tunaParagraphIndex)
      expect(tunaMarkerIndex).toBeLessThan(thirdParagraphIndex)
      // 매칭 실패한 사진은 초밥/참치 문단(이미 쓰인 자리)이 아니라 그 뒤 비어있는 문단에 위치
      expect(randomMarkerIndex).toBeGreaterThan(thirdParagraphIndex)
    })

    it("노션에 사진이 무작위 순서로 첨부돼도 디저트는 항상 다른 모든 음식 사진보다 뒤에 배치된다 (회귀 테스트)", async () => {
      // 사용자 신고: 오마카세 코스 특성상 아이스크림(디저트)이 마지막에 나와야
      // 자연스러운데, 노션에 사진을 순서 없이 첨부하면 디저트 사진 뒤에 다른 음식
      // (예: 새우볶음) 사진이 나오는 사고가 있었다. 비전 분석이 courseStage를
      // 정확히 분류하면(코스 순서 신호), 디저트 사진이 다른 모든 비-디저트 사진보다
      // 항상 뒤(더 늦은 문단)에 위치해야 한다.
      process.env.LLM_API_KEY = "test-key"
      fetchMock.mockResolvedValue({
        ok: true,
        headers: { get: () => "image/jpeg" },
        arrayBuffer: async () => new ArrayBuffer(4),
      })
      generateContentMock
        .mockResolvedValueOnce({
          text: "안녕하세요.\n\n처음 시작은 상큼한 샐러드가 나온다 정말 신선했다.\n\n이어서 신선한 사시미가 나왔는데 훌륭했다.\n\n그리고 다양한 초밥이 이어졌다.\n\n마지막 코스까지 알찼다.\n\n마무리 인사.",
        })
        // 비전 배치 분석: 노션 첨부 순서는 디저트→전채→회→초밥이지만, 코스단계는
        // 각각 디저트/전채/회/초밥으로 정확히 분류된다.
        .mockResolvedValueOnce({
          text: "1) 아이스크림, 그릇 | 아니오 | 아니오 | 아니오 | 디저트\n2) 샐러드, 야채 | 아니오 | 아니오 | 아니오 | 전채\n3) 사시미, 광어 | 아니오 | 아니오 | 아니오 | 회\n4) 초밥, 클로즈업 | 아니오 | 아니오 | 아니오 | 초밥",
        })
        // 이미지-문단 LLM 매칭은 실패시켜(파싱 불가 응답) 결정론적 폴백
        // (matchImagesMonotonicByStage)이 순서를 보장하는지 검증한다.
        .mockResolvedValueOnce({ text: "매칭할 수 없습니다." })

      const { content: result } = await generateNaverDraft({
        ...mockPost,
        contentAttachments: [
          { kind: "image", url: "https://s3.example.com/dessert.jpg" },
          { kind: "image", url: "https://s3.example.com/appetizer.jpg" },
          { kind: "image", url: "https://s3.example.com/sashimi.jpg" },
          { kind: "image", url: "https://s3.example.com/sushi.jpg" },
        ],
      })

      const dessertMarkerIndex = result.indexOf("https://s3.example.com/dessert.jpg")
      const appetizerMarkerIndex = result.indexOf("https://s3.example.com/appetizer.jpg")
      const sashimiMarkerIndex = result.indexOf("https://s3.example.com/sashimi.jpg")
      const sushiMarkerIndex = result.indexOf("https://s3.example.com/sushi.jpg")

      // 전부 포함 불변식: 네 장 모두 실제로 배치된다
      expect(dessertMarkerIndex).toBeGreaterThan(-1)
      expect(appetizerMarkerIndex).toBeGreaterThan(-1)
      expect(sashimiMarkerIndex).toBeGreaterThan(-1)
      expect(sushiMarkerIndex).toBeGreaterThan(-1)

      // "순서 상관없이 내용이 맞는 문단에 매칭해달라"는 요청에 따라 비-디저트 사진들
      // 사이의 코스 순서(전채→회→초밥) 강제는 더 이상 검증하지 않는다(의도적 정책 변경).
      // 디저트만은 여전히 다른 모든 음식 사진보다 항상 뒤에 위치해야 한다.
      expect(dessertMarkerIndex).toBeGreaterThan(appetizerMarkerIndex)
      expect(dessertMarkerIndex).toBeGreaterThan(sashimiMarkerIndex)
      expect(dessertMarkerIndex).toBeGreaterThan(sushiMarkerIndex)
    })

    it("이미지-문단 LLM 매칭이 코스 순서를 지키는 유효한 응답을 반환하면 그 결과를 그대로 신뢰한다", async () => {
      process.env.LLM_API_KEY = "test-key"
      generateContentMock
        .mockResolvedValueOnce({
          text: "안녕하세요.\n\n처음에는 상큼한 샐러드가 나왔다 아주 신선했다.\n\n이어서 두툼한 사시미도 나왔는데 정말 훌륭했다.\n\n마무리 인사.",
        })
        // LLM 매칭 응답: 샐러드 사진(I1)을 P1, 사시미 사진(I2)을 P2에 배정(유효한 코스 순서)
        .mockResolvedValueOnce({
          text: '[{"image":1,"paragraph":1},{"image":2,"paragraph":2}]',
        })

      const { content: result } = await generateNaverDraft({
        ...mockPost,
        contentAttachments: [
          { kind: "image", url: "https://s3.example.com/salad.jpg", label: "샐러드 접시" },
          { kind: "image", url: "https://s3.example.com/sashimi.jpg", label: "사시미 모둠" },
        ],
      })

      const saladParagraphIndex = result.indexOf("샐러드가 나왔다")
      const sashimiParagraphIndex = result.indexOf("사시미도 나왔는데")
      const saladMarkerIndex = result.indexOf("https://s3.example.com/salad.jpg")
      const sashimiMarkerIndex = result.indexOf("https://s3.example.com/sashimi.jpg")

      // LLM 매칭 응답이 지시한 대로("사진 → 설명" 순서로) 각자의 문단 바로 앞에 배치된다
      expect(saladMarkerIndex).toBeLessThan(saladParagraphIndex)
      expect(sashimiMarkerIndex).toBeLessThan(sashimiParagraphIndex)
      expect(saladMarkerIndex).toBeLessThan(sashimiMarkerIndex)
    })

    it("디저트는 뒤쪽 20% 풀이 아니라 진짜 마지막 후보 문단부터 채워, 디저트와 마지막 문단 사이에 빈 공백이 남지 않는다 (회귀 테스트)", async () => {
      // 실측 확인된 사고: 예전에는 "뒤쪽 20% 풀 중 최소 사용" 방식(createLeastUsedPicker)이라
      // 디저트 사진이 1장뿐이면 그 풀의 맨 앞(P9)에 배치되고 진짜 마지막 문단(P10)은
      // 아무도 못 쓰는 빈 공백으로 남았다(비-디저트는 디저트보다 뒤에 못 오므로). 이제는
      // 뒤에서부터 순서대로 채워 디저트가 항상 진짜 마지막 후보 문단에 온다.
      process.env.LLM_API_KEY = "test-key"
      const bodyParagraphs = Array.from(
        { length: 10 },
        (_, i) => `P${i + 1} 문단 내용입니다 여기에는 사진이 들어갈 만큼 충분히 긴 내용이 있습니다.`
      ).join("\n\n")
      generateContentMock.mockResolvedValueOnce({
        text: `안녕하세요.\n\n${bodyParagraphs}\n\n마무리 인사.`,
      })

      const { content: result } = await generateNaverDraft({
        ...mockPost,
        contentAttachments: [{ kind: "image", url: "https://s3.example.com/dessert.jpg", label: "아이스크림" }],
      })

      const p9Index = result.indexOf("P9 문단")
      const p10Index = result.indexOf("P10 문단")
      const dessertMarkerIndex = result.indexOf("https://s3.example.com/dessert.jpg")

      // 디저트 마커는 P9 문단 뒤, P10 문단 바로 앞(="사진 → 설명")에 위치해야 한다
      expect(dessertMarkerIndex).toBeGreaterThan(p9Index)
      expect(dessertMarkerIndex).toBeLessThan(p10Index)
    })

    it("총평이 서로 다른 논점의 여러 문장을 한 문단에 몰아 쓰면, 2문장 단위로 강제 재분할한다 (회귀 테스트)", async () => {
      process.env.LLM_API_KEY = "test-key"
      // 전반적 총평(1문장) + 특정 대상 한정 코멘트(2문장) + 가격 평가(1문장), 총 4문장이
      // 한 문단에 몰려 있는 상황(실측 확인: 오마카세 후기에서 이 부분만 줄바꿈 없이 이어짐).
      const closingSummary =
        "가성비 좋게 오마카세를 즐기고 싶은 날 오면 좋을 것 같다. " +
        "간만에 남편이랑 먹으러 간건데 생각했던 조용한 분위기가 아니라서 조금 당황했다. " +
        "연인과 특별한 기념일에 가기엔 비추, 친구랑 편하게 먹으러 가기엔 왕 추천이다. " +
        "5만원에 이 정도 코스면 훌륭한 듯."
      generateContentMock.mockResolvedValueOnce({
        text: `안녕하세요, 아기부리새예요.🙌\n\n가게 분위기는 아늑하다.\n\n${closingSummary}\n\n위치는 요기 ▼\n\n[참고링크 - 지도: https://map.naver.com/p/entry/place/123]\n\n👋그럼 다들 맛있는 하루 보내세요.👋\n\n#맛집 #오마카세`,
      })

      const { content: result } = await generateNaverDraft(mockPost)

      // 4문장이 한 문단이 아니라, 2문장씩 빈 줄로 나뉜 두 문단으로 쪼개져야 한다.
      expect(result).toContain("조금 당황했다.\n\n연인과 특별한 기념일")
      // 총평이 쪼개져도 순서(총평 → 지도 → 마무리 인사)는 그대로 유지되어야 한다.
      const summaryIndex = result.indexOf("가성비 좋게")
      const mapIndex = result.indexOf("위치는 요기")
      const greetingIndex = result.indexOf("그럼 다들")
      expect(summaryIndex).toBeGreaterThan(-1)
      expect(mapIndex).toBeGreaterThan(summaryIndex)
      expect(greetingIndex).toBeGreaterThan(mapIndex)
    })
  })

  describe("redistributeForDensity", () => {
    it("문단 사이 공백이 maxGap을 넘으면 사진이 몰린 문단에서 1장을 빌려와 공백을 메운다", () => {
      // 사진 3장이 전부 문단1에 몰리고 문단2~6은 비어있는 상황(공백 5) - maxGap=2를
      // 넘으므로 문단1에서 빌려와 재배치해야 한다.
      const result = redistributeForDensity([1, 1, 1], [1, 2, 3, 4, 5, 6], 2)

      const usage = new Map<number, number>()
      result.forEach((idx) => usage.set(idx, (usage.get(idx) ?? 0) + 1))

      // 문단1에 3장이 그대로 몰려있지 않고 일부가 다른 문단으로 옮겨졌다
      expect(usage.get(1)).toBeLessThan(3)
      // 총 사진 장수(3장)는 변하지 않는다 — 옮길 뿐 없애거나 만들어내지 않는다
      expect(result).toHaveLength(3)
    })

    it("빌려올 여분이 없으면(모든 문단에 최대 1장) 공백을 그대로 둔다", () => {
      // 문단1, 문단10에만 사진이 하나씩 있고 그 사이는 전부 비어있어도, 여분이 없으면
      // (모두 정확히 1장) 억지로 사진을 만들어내지 않는다.
      const result = redistributeForDensity(
        [1, 10],
        [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
        2
      )

      expect(result).toEqual([1, 10])
    })

    it("공백이 maxGap 이하면 재배치하지 않는다", () => {
      const result = redistributeForDensity([1, 4], [1, 2, 3, 4], 2)

      expect(result).toEqual([1, 4])
    })

    it("멀리 떨어진 여분보다 공백에 더 가까운 여분을 우선 빌려온다 (회귀 테스트: 전혀 다른 코스의 사진이 멀리 이동하던 문제)", () => {
      // 문단9에 사진 2장(공백과 먼 여분), 문단2에 사진 2장(공백과 가까운 여분)이 몰려
      // 있고, 문단3~5에는 사진이 전혀 없어(gapRun=3>maxGap=2) 공백이 생긴다. 예전 로직은
      // result 배열상 먼저 등장하는 여분(문단9)을 무조건 가져다 써서, 완전히 다른 코스의
      // 사진이 멀리 떨어진 공백으로 이동하는 사고(실측: 샐러드/계란찜/참치뱃살 사진 이동)로
      // 이어졌다. 새 로직은 공백과의 거리가 더 가까운 문단2의 여분을 선택해야 한다.
      const memberParagraphIndex = [9, 9, 2, 2]
      const orderedCandidates = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]

      const result = redistributeForDensity(memberParagraphIndex, orderedCandidates, 2)

      const fillerMemberIndex = result.findIndex((idx) => idx === 5)
      expect(fillerMemberIndex).toBeGreaterThanOrEqual(0)
      // 공백(문단5)을 메운 사진은 "문단2" 쪽 여분(가까운 쪽)이어야지, "문단9" 쪽 여분(먼 쪽)이면 안 된다.
      expect(memberParagraphIndex[fillerMemberIndex]).toBe(2)
    })

    it("내용 매칭으로 확정된 멤버(protectedMemberIndexes)는 donor로 빌려가지 않는다", () => {
      // 정확히 매칭된 사진을 공백 메우기 때문에 다시 옮기면 "매칭이 맞았는데 재배치로
      // 다시 틀어지는" 역효과가 난다. 문단2에 여분 2장이 있어도 그 멤버들이 보호
      // 대상이면 공백을 채우지 못하고 그대로 둬야 한다.
      const memberParagraphIndex = [2, 2]
      const orderedCandidates = [1, 2, 3, 4, 5, 6]
      const protectedMemberIndexes = new Set([0, 1])

      const result = redistributeForDensity(memberParagraphIndex, orderedCandidates, 2, protectedMemberIndexes)

      expect(result).toEqual([2, 2])
    })
  })

  describe("buildImageAnchorMap", () => {
    const image = (id: string, url: string, caption = ""): NotionBlock => ({
      id,
      type: "image",
      content: caption,
      imageUrl: url,
    })
    const text = (id: string, content: string): NotionBlock => ({ id, type: "paragraph", content })

    it("[사진][설명] 구조에서 두 번째 사진부터 앵커가 직전 사진의 설명으로 밀리지 않고 자기 자신의 직후 텍스트를 가리킨다 (회귀 테스트)", () => {
      // 실측 확인된 사고: 저자가 [사진A][설명A][사진B][설명B] 순으로 쓰면, 예전 구현은
      // 사진B의 앵커로 "설명B"가 아니라 "설명A"를 골라 매칭 전체가 한 칸씩 밀렸다.
      const blocks: NotionBlock[] = [
        image("img-a", "https://example.com/a.jpg"),
        text("t-a", "샐러드와 계란찜이 나왔다"),
        image("img-b", "https://example.com/b.jpg"),
        text("t-b", "사시미 5점이 나왔다"),
        image("img-c", "https://example.com/c.jpg"),
        text("t-c", "참치뱃살이 나왔다"),
      ]

      const anchorMap = buildImageAnchorMap(blocks)

      expect(anchorMap.get("https://example.com/a.jpg")).toContain("샐러드와 계란찜이 나왔다")
      expect(anchorMap.get("https://example.com/b.jpg")).toContain("사시미 5점이 나왔다")
      expect(anchorMap.get("https://example.com/b.jpg")).not.toContain("샐러드와 계란찜이 나왔다")
      expect(anchorMap.get("https://example.com/c.jpg")).toContain("참치뱃살이 나왔다")
      expect(anchorMap.get("https://example.com/c.jpg")).not.toContain("사시미 5점이 나왔다")
    })

    it("사진 바로 다음에 텍스트가 없으면(사진이 연달아 붙음) 직전 텍스트를 보조로 사용한다", () => {
      const blocks: NotionBlock[] = [
        text("t-0", "오늘의 코스"),
        image("img-a", "https://example.com/a.jpg"),
        image("img-b", "https://example.com/b.jpg"),
        text("t-a", "샐러드가 나왔다"),
      ]

      const anchorMap = buildImageAnchorMap(blocks)

      // img-a는 직후가 다른 사진(img-b)이라 직후 텍스트가 없으므로, 직전 텍스트("오늘의 코스")를 보조로 쓴다.
      expect(anchorMap.get("https://example.com/a.jpg")).toContain("오늘의 코스")
      // img-b는 직후 텍스트("샐러드가 나왔다")가 있으므로 그것을 우선 사용한다.
      expect(anchorMap.get("https://example.com/b.jpg")).toContain("샐러드가 나왔다")
    })
  })
})
