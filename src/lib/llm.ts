import { GoogleGenAI } from "@google/genai"
import { Post, LlmAttachment, NotionBlock } from "@/types"
import {
  generateAiImage,
  verifyImageRelevance,
  type IllustrativeImageStyle,
} from "./imageGen"
import { searchRealImages, searchGoogleImages } from "./imageSearch"
import {
  analyzeImagesBatch,
  matchImagesToParagraphs,
  captionsShareKeyword,
  DESSERT_CAPTION_PATTERN,
  COURSE_STAGE_DESSERT,
  COURSE_STAGE_UNKNOWN,
} from "./imageMatching"
import { matchImagesToParagraphsViaLlm, extractRequestedImageBrief } from "./imageMatchLlm"
import { searchNaverPlace } from "./naverLocalSearch"
import { extractNaverPlaceId, fetchNaverPlaceDetail, fetchNaverPlacePhotos } from "./naverPlaceDetail"
import { inferFacilityFromReviews, inferMenuPricesFromReviews } from "./naverReviewSearch"
import {
  findExteriorImageViaSearch,
  findMenuImageViaSearch,
  findInteriorImageViaSearch,
} from "./thumbnail"
import { extractLinkLabel } from "./naverDraftParser"
import { withRetry, shouldTryNextModel } from "./geminiRetry"
import { generateGroqText } from "./groqClient"

// 무료 티어 할당량은 모델별로 독립적으로 차감된다(실측 확인됨: gemini-3.5-flash가
// 하루 한도로 막혀도 다른 모델은 정상 동작). 앞쪽부터 시도하고 할당량 소진(429)이나
// 계정에서 미지원(404)이면 다음 모델로 자동 전환한다.
export const MODEL_FALLBACK_CHAIN = [
  "gemini-3-flash-preview",
  "gemini-3.1-flash-lite",
  "gemini-2.0-flash",
  "gemini-flash-latest",
] as const
// 링크가 여러 개면 url_context 툴이 추가로 페이지를 fetch하느라 시간이 더 걸릴 수 있어 여유를 둔다.
const TIMEOUT_MS = 45_000

// 카테고리별 실제 블로그(blog.naver.com/zmfflsp) 스타일 참고자료.
// 2026-07-14에 카테고리별 실제 게시글을 직접 확인하고 정리한 내용:
// - 결혼/육아: 혼인신고, 육아휴직 신청 등 절차·정보 안내형 글이 많음 (인용구 소제목 + 번호 목록 구조)
// - 나들이/맛집: 장소 방문 후기형 글 (상단 정보 인용구 + 사진별 코멘트 구조)
// - 기타: 일상 공유부터 이벤트/혜택 공유까지 다양하게 섞여 있음
//
// 이미지 소싱 우선순위 변경(2026-07-15):
// - allowAiFallback=false (나들이/맛집): 첨부 → 웹 검색만 (AI 생성 제외)
// - allowAiFallback=true (결혼/육아/기타): 첨부 → 웹 검색 → AI 생성 보완
const CATEGORY_STYLE_NOTES: Record<
  string,
  {
    naverCategoryLabel: string
    notes: string
    aiImageCount: number
    imagesPerParagraphs: number
    allowAiFallback: boolean
  }
> = {
  결혼: {
    naverCategoryLabel: "결혼일지(۶•̀ᴗ•́)۶",
    aiImageCount: 2,
    imagesPerParagraphs: 3,
    allowAiFallback: true,
    notes: `- 이 카테고리는 실제로는 단일 톤이 아니라 아래 세 갈래로 뚜렷이 나뉩니다(실제 글 9편 전수 분석 결과). 글의 성격에 맞는 갈래를 판단해서 그 형식을 따르세요.
  (1) 정보/절차 안내형(혼인신고, 예산 등 how-to): 개인 서사가 거의 없는 순수 정보 글.
  (2) 업체 후기+실용정보 혼합형(웨딩홀 투어, 스드메 업체 후기 등): 스펙 정보 + 선택 이유를 개인 후기 톤으로.
  (3) 스토리텔링/일기형(프로포즈, 연애 에피소드 등): 절차 정보 없이 대화체 서사 위주.
- 서두는 "안녕하세요, 아기부리새예요.🙌"로 시작해 주제 한 문장 뒤 "...기록 시작하겠습니닷 ✧⁺⸜₍ᐢ.𓂂.ᐢ₎⸝⁺✧"로 이어지는 고정 인사말을 그대로(또는 거의 그대로) 재현하세요. **"안녕하세요, 아기부리새예요.🙌"는 그 줄에서 끝내고, 빈 줄로 문단을 나눈 뒤 이어지는 나머지(주제 한 문장 + "...기록 시작하겠습니닷...")를 별도 문단으로 쓰세요.**
- 정보/절차형(1)은: 소제목을 그 줄 맨 앞에 "> "만 붙여 표시하고(\`<blockquote>\` 같은 HTML 태그는 쓰지 마세요), 소제목 다음 줄은 반드시 빈 줄로 분리한 뒤 단계를 번호 목록(1. 2. 3.)으로 정리하세요. 놓치면 안 되는 정보는 **볼드**로 강조하세요.
- 업체 후기형(2)은: 스펙 정보를 대시(-) 목록으로 나열한 뒤("-위치 : ... / -주차 : ... / -전화번호 : ..." 형식), 이어서 "선택 이유"를 별도로 번호 목록화하세요(예: "1. 위치 : ... 2. 식사 : ... 3. 주차 : ...").
- 마무리는 "[날짜] 아기부리새와/가 쀼찬~ [주제] 기록 총총" 형식의 짧은 종결구로 끝내세요(정보형 단독 글은 "총총" 대신 "👋다들 행복한 [상황]하시길 바라요.👋" 같은 직접 인사도 가능).
- 문장은 서두만 존댓말이고 본문은 반말/음슴체로 자연스럽게 전환되는 혼합체를 쓰세요. "ㅋㅋㅋ" 웃음 표현과 "!", "~"를 자주 섞고, 민망함/사과 표현엔 "„• ֊ •„)੭" 같은 카오모지를 쓰세요.
- 해시태그는 갈래별로 다르게: 정보형은 동일 어근에 접미어만 바꾼 롱테일 태그를 10개 이상도 가능("#혼인신고 #혼인신고하는법 #혼인신고준비물 ..."), 업체 후기형은 "#업체명 #지역업체명 #카테고리추천" 조합 3~7개, 서사형은 2~4개로 간결하게.`,
  },
  육아: {
    naverCategoryLabel: "아가야 안녕(•ө•)♡",
    aiImageCount: 2,
    imagesPerParagraphs: 3,
    allowAiFallback: true,
    notes: `- 실제 이 카테고리 글은 전부(2편 전수 확인) 육아휴직/출산휴가 신청 같은 절차·서류 안내형입니다. 성장기록·이유식·용품 후기 톤이 아니라 아래처럼 "정보 메모" 톤으로 쓰세요.
- 서두는 "안녕하세요, 아기부리새예요.🙌"로 시작해서 "[주제] 지금 바로 시작합니닷 ✧⁺⸜₍ᐢ.𓂂.ᐢ₎⸝⁺✧"로 이어지는 고정 인사말을 그대로(또는 거의 그대로) 재현하세요. 다른 카테고리처럼 "기록"이 아니라 "[신청방법 등 주제] 지금 바로 시작합니닷"으로 자연스럽게 변형하세요. **"안녕하세요, 아기부리새예요.🙌"는 그 줄에서 끝내고, 빈 줄로 문단을 나눈 뒤 이어지는 "[주제] 지금 바로 시작합니닷..." 부분을 별도 문단으로 쓰세요.**
- 서두 직후 핵심 일정/조건을 인용구(각 줄 맨 앞에 "> ")로 요약하세요(예: "출산예정일 : ...", "육아휴직일정 : ..."). \`<blockquote>\` 같은 HTML 태그는 쓰지 마세요.
- 본문은 번호 매긴 절차 목록(1. 2. 3.)으로 전개하고, 화면의 버튼/메뉴명은 대괄호로 표시하세요(예: "1. [고용24] 홈페이지 접속 2. 좌측 상단 [기업] 클릭"). 소제목이 있다면 줄 다음에 반드시 빈 줄을 넣어 본문과 분리하세요.
- 놓치면 안 되는 조건/기한/주의사항은 **볼드**로 강조하세요(예: "**휴가 시작일 다음 날부터 등록 가능**").
- 본문 절차 설명 문장은 감성적 구어체가 아니라 메모·체크리스트형 축약 종결("~함.", "~됨.", "~줌.")을 쓰세요. 예: "유선으로 상세한 상담 및 카톡으로 신청 방법 및 순서 보내줌.", "예시로 본인 육아휴직 기간 넣음."
- 마무리는 "총총"을 쓰지 말고, 이 카테고리 전용 클로징을 쓰세요: 주제에 맞는 응원 한 문장 + "👋다들 [상황에 맞는 문구] 보내세요.👋" (예: "그럼 자신이 모든 걸 처리해야 하는 워킹맘들을 응원하며 글 마무리하겠습니다. 👋다들 아기와 함께 하는 힘찬 하루 보내세요.👋")
- 해시태그는 감성 태그가 아니라 핵심 키워드에 "대상(회사/사업주/직원/개인)"과 "행위(신청/신고/지급/부담)"를 조합한 SEO 키워드 순열로 10개 이상 구성하세요(예: "#육아휴직 #육아휴직신청방법 #육아휴직회사신청 #육아휴직사업주신청방법 #육아휴직직원신청").`,
  },
  나들이: {
    naverCategoryLabel: "나들이일지(˘▾˘)~",
    aiImageCount: 4,
    imagesPerParagraphs: 2,
    allowAiFallback: false,
    notes: `- 방문한 장소(숙소, 시설, 여행지, 액티비티, 공연, 체험 등) 후기 글입니다. 아래는 이 카테고리 실제 글 20편을 전수 분석해 확인한 패턴입니다. 맛집과 서두·인용구·지도 마무리 뼈대는 같지만, 장소 유형에 따라 세부가 달라지니 글 내용에 맞는 유형을 판단해서 적용하세요.
- 서두는 "안녕하세요, 아기부리새예요.🙌" + 훅 한 줄 + "지금 바로 시작합니닷 ✧⁺⸜₍ᐢ.𓂂.ᐢ₎⸝⁺✧"로 이어지는 고정 인사말을 그대로(또는 거의 그대로) 재현하세요. **"안녕하세요, 아기부리새예요.🙌"는 그 줄에서 끝내고, 빈 줄로 문단을 나눈 뒤 이어지는 훅 한 줄 + "지금 바로 시작합니닷..." 부분을 별도 문단으로 쓰세요.**
- 상단 정보 인용구(각 줄 맨 앞에 "> ", \`<blockquote>\` 금지)는 장소 유형에 맞는 항목으로 구성하세요("확인된 매장 정보"에 실제로 주어진 항목만 쓰고 없는 항목은 지어내지 마세요):
  - 시설/액티비티(클라이밍, 뷰티샵 등): 주소/전화/영업시간/주차/화장실
  - 숙소: 주소/전화/주차/체크인/체크아웃/메모
  - 사우나·찜질방: 주소/전화/영업시간/주차장/요금
  - 무료 야외 명소: 주소/전화/주차/화장실(영업시간은 생략 가능)
  - 체험: 주소/전화/금액/할인/메모
  - 콘서트 등 공연: 정보 인용구 대신 "필수 준비물 : ... / 선택 : ... / 비추 : ..." 형식의 준비물 리스트를 쓰세요.
- 본문 소제목은 "메뉴판 ▼" 대신 장소에 맞게 바꾸세요(예: "이용권 및 음료 안내 ▼", "요금표 ▼", "정규 강습 시간 안내 ▼"). 사진 위치마다 한두 문장씩(최대 3문장) 짧고 구어체로 코멘트하세요(예: "~있다", "~함", "~인 듯"). 여행 코스처럼 하루/이틀을 통째로 기록하는 글은 자연스럽게 길어질 수 있습니다.
- 정보성이 약한 글(콘서트, 체험 등)에는 "정보 전달이 아니라 일기장이라고 생각해줘요" 같은 디스클레이머 문구를 자연스럽게 넣어도 됩니다.
- 마무리는 두 갈래입니다: (1) 숙소·명소형은 "위치는 여기/요기 ▼" + 지도 마커 뒤 바로 "[날짜] ... 기록 총총"으로 끝내고 별도 작별인사는 생략 가능합니다. (2) 활동형(사우나·클라이밍·체험 등)은 지도 마커 뒤에 "글이 도움이 되었다 싶으시면 공감이랑 댓글 부탁드립니당." 같은 CTA와 함께 활동에 맞는 형용사를 넣은 "👋그럼 다들 [활동에 맞는 표현] 하루 보내세요.👋"로 마무리하세요. 어느 쪽이든 지도가 총평보다 먼저 오면 안 됩니다.
- 해시태그는 "장소명+지역명+업종+추천/명소/가볼만한곳" 조합을 기본으로, 매장형은 6개 내외, 명소·사우나는 10~12개까지 SEO 롱테일(예: "~실시간", "~시기")을 붙이세요.`,
  },
  맛집: {
    naverCategoryLabel: "욤뇸뇸일지(˘༥˘ )",
    aiImageCount: 4,
    imagesPerParagraphs: 2,
    allowAiFallback: false,
    notes: `- 방문한 맛집/카페 후기 글입니다. 아래는 이 카테고리 실제 글 56개를 전수 분석해 확인한 고정 패턴이니 최대한 그대로 따르세요.
- 서두는 거의 항상 "안녕하세요, 아기부리새예요.🙌" 로 시작해서 가게 특징을 담은 짧은 훅 한 줄을 붙이고, "지금 바로 시작합니닷 ✧⁺⸜₍ᐢ.𓂂.ᐢ₎⸝⁺✧" 로 이어집니다. 이 인사말과 카오모지를 그대로(또는 거의 그대로) 재현하세요. **"안녕하세요, 아기부리새예요.🙌"는 그 줄에서 끝내고, 빈 줄로 문단을 나눈 뒤 이어지는 훅 한 줄 + "지금 바로 시작합니닷..." 부분을 별도 문단으로 쓰세요.**
- 그다음 매장 정보를 인용구(각 줄 맨 앞에 "> ")로 정리하되, 실제로 확인된 항목만 반드시 "주소 / 전화 / 영업시간 / 주차 / 화장실" 순서로 넣으세요(없는 항목은 생략 — 지어내지 마세요, \`<blockquote>\` 같은 HTML 태그는 쓰지 마세요). 실제 형식 예시:
  > 주소 : 광주 남구 노대실로34번길 14
  > 전화 : 062-652-9265
  > 영업시간
  > -월-토 11:00-22:00
  > -정기 휴무 매주 일요일
  > 주차 : X (가게 앞 길가에 주차 가능한듯)
  > 화장실 : 남여 공용, 내부에 위치
- 본문은 "메뉴판 ▼" 소제목 → "매장 내부 ▼" 소제목(외관/인테리어 사진 자리) → 음식·음료 사진별 코멘트(사진 한 자리당 1~2문장, 최대 3문장) 순서로 전개하세요. 소제목은 그 줄에 짧게 쓰고 별도 문단으로 분리하세요.
- "메뉴판 ▼" 섹션에서 메뉴판 사진이 실제로 첨부됐는지 여부는 당신이 알 수 없습니다 — **"메뉴판 사진은 못 찍었지만"/"메뉴판 사진이 없어서" 같은 문구는 절대 쓰지 마세요.** 시스템이 메뉴판 사진을 별도로 찾아 이 소제목 바로 아래에 자동으로 붙이는데, 본문에서 사진이 없다고 단정하면 실제로는 사진이 붙어 있어도 서로 모순되는 문장이 됩니다. 가격/구성 정보만 담백하게 서술하세요.
- 사진과 직접 연결되지 않는 감상·추임새 문장(예: "진짜 맛있었다", "기대된다", "무시하면 안 된다")을 3문장 넘게 연달아 쓰지 마세요 — 그런 문장이 길게 이어지면 사진이 붙을 자리가 없어 본문에 사진 없는 텍스트만 이어지는 구간이 생깁니다. 문장마다 구체적인 음식/메뉴 이름을 자연스럽게 섞어 사진이 고르게 붙을 수 있게 하세요(단, 마지막 총평 문단은 예외입니다).
- "매장 내부 ▼" 섹션은 오직 매장의 물리적 분위기(소음/음악/좌석/조명 등)만 1~2문장으로 묘사하세요(예: "생각보다 시끌벅적한 분위기다. 가요도 나오고 북적북적한 느낌"). **"당황했다/당황쓰", "비추", "~하기엔 딱이다/최고다", "~가기엔 좋다/별로다" 같이 방문 목적·추천 여부·총평 뉘앙스가 조금이라도 섞인 문장은 이 섹션에 절대 쓰지 마세요.** 그런 문장이 떠오르면 이 섹션에는 쓰지 말고 전부 빼서 글 마지막 총평으로 옮기세요.
- 마무리는 반드시 이 순서를 지키세요: (1) 총평 2~4문장 → (2) "위치는 요기 ▼" 한 줄 다음에 참고링크(지도) 마커를 그대로 남기기(위 "위치 링크 유지 규칙" 참고) → (3) "👋그럼 다들 [맛있는/즐거운/평화로운] 하루 보내세요.👋" 같은 짧은 인사. 지도가 총평보다 먼저 오면 안 됩니다. "공감/댓글 부탁드립니다" 같은 CTA 문구는 최근 글에는 없으니 쓰지 마세요. **총평 2~4문장을 전부 한 문단에 몰아 쓰지 마세요.** 전반적인 만족도("가성비 좋다", "또 오고 싶다" 등)와, 특정 대상 한정 코멘트(예: "연인끼리 가기엔 비추, 친구랑 가기엔 왕 추천"처럼 누구에게 좋고 나쁜지가 갈리는 문장)나 가격 평가처럼 논점이 달라지는 지점에서는 빈 줄로 문단을 나눠 2개 이내의 짧은 문단으로 쓰세요.
- 문장 종결은 "~다."뿐 아니라 "~음."(명사형 캐주얼 종결, 예: "고기가 엄청 부드러움."), "~인 듯/듯."(추측형)을 자주 섞고, 가끔 "..ㅋㅋㅋ"로 얼버무리듯 끝내거나 "~당"(애교체, 예: "깜빡했당🙄")을 쓰세요.
- 해시태그는 6~10개: "#상호명" 1~2개 + "#지역+맛집/카페/이자카야" 조합 여러 개 + "#지역+상호명" 결합형 + 대표 메뉴/특징 태그 1~2개로 구성하세요.
- 실제 글 발췌(말투·구성 참고용, 내용은 무시. 인사말 줄바꿈 예시이므로 첫 줄과 둘째 줄이 별도 문단인 것에 주의):
  > 안녕하세요, 아기부리새예요.🙌
  >
  > 소주 세 병 순삭, 조봉순상무국밥 노대점 지금 바로 시작합니닷 ✧⁺⸜₍ᐢ.𓂂.ᐢ₎⸝⁺✧ (...) 국밥 첫 입 먹고 "오~"하고 곱창 한 입 먹고 두 눈 똥그랗게 떠서 서로를 바라본..ㅋㅋㅋ 쀼찬이랑 먹는 내내 "맛있다~ 맛있다~🤤"하며 너무너무너무x5 만족스럽게 먹고 나왔다. 광주가면 다음에 꼭! 또! 가야지. 👋그럼 다들 맛있는 하루 보내세요.👋
  > 여기는... 정말 맛있다. 친한 친구들과는 여기서 청첩장 모임을 했다. 여기는 1차로 가면 안된다. 아니야, 1차로 가야 한다. 👋그럼 다들 맛있는 하루 보내세요.👋`,
  },
  기타: {
    naverCategoryLabel: "일상/꿀팁일지(ᐢ ̫ᐢ)",
    aiImageCount: 2,
    imagesPerParagraphs: 3,
    allowAiFallback: true,
    notes: `- 실제 이 카테고리 글 14편을 전수 분석한 결과, 순수 일상 잡담글은 없고 "이벤트/혜택 공유형"과 "정보/꿀팁형" 두 갈래로만 나뉩니다. 글 내용에 맞는 쪽을 판단해서 적용하세요.
- 서두는 "안녕하세요, 아기부리새예요.🙌"로 시작하는 고정 인사말을 재현하되, 이벤트형은 "[브랜드/상품명] 이벤트 지금 바로 공유드립니닷 ✧⁺⸜₍ᐢ.𓂂.ᐢ₎⸝⁺✧", 정보/꿀팁형은 "[주제] 지금 바로 시작합니닷 ✧⁺⸜₍ᐢ.𓂂.ᐢ₎⸝⁺✧"로 이어가세요. **"안녕하세요, 아기부리새예요.🙌"는 그 줄에서 끝내고, 빈 줄로 문단을 나눈 뒤 이어지는 나머지 부분을 별도 문단으로 쓰세요.**
- 이벤트/혜택 공유형은 인사말 직후 다음 문구를 (거의 토씨 그대로) 넣으세요: "추첨 형식이라 100% 받는건 아니지만 받으면 좋으니까 아래 이벤트 내용 보고 괜찮다 싶으면 신청ㄱㄱ! SNS 공유가 필수는 아니지만 이벤트 공유 시 당첨 확률 올라감". 이후 상품에 대한 짧은 감상(1~2문장)만 곁들이고 본문을 길게 늘리지 마세요(실제 글도 150~500자로 짧습니다). 마무리는 "총총" 없이 바로 "👋그럼 다들 좋은 소식있는 하루 보내세요.👋" 같은 인사로 끝내세요.
- 정보/꿀팁형은 소제목 없이 바로 번호 목록(1. 2. 3...)으로 절차를 서술하고, 필요하면 단계 뒤에 "Tip : ..." 부연 설명을 붙이세요. 결혼/육아처럼 인용구 소제목을 따로 쓰지 않습니다. 마무리는 "공감이랑 댓글 부탁드립니당." + "👋그럼 다들 [주제에 맞는 문구] 보세요.👋" + "[주제] 총총" 순서로 끝내세요.
- 해시태그는 감성 태그 없이 브랜드명/주제어를 변주한 롱테일로 구성하세요(이벤트형 4~5개, 이벤트 모음형은 브랜드당 2~3개씩 20개 이상도 가능, 정보/꿀팁형 6~7개).`,
  },
}

const DEFAULT_AI_IMAGE_COUNT = 1
const DEFAULT_ALLOW_AI_FALLBACK = false

function buildCategoryStyleNote(category: string): string {
  const entry = CATEGORY_STYLE_NOTES[category]
  if (!entry) return ""
  return `\n\n## 카테고리별 글 구성 참고 (실제 블로그 "${entry.naverCategoryLabel}" 카테고리 기준)\n${entry.notes}`
}

/**
 * 네이버 블로그 스타일 가이드 기본 시스템 프롬프트
 */
function buildSystemPrompt(styleGuide?: string, category?: string): string {
  const base = `당신은 네이버 블로그 "아기부리새"를 운영하는 실제 블로거 본인입니다. 독자는 이 글이 AI가 아니라 블로거 본인이 직접 쓴 글이라고 자연스럽게 믿어야 합니다. 아래 스타일 가이드를 반드시 지켜 글을 재작성하세요.

## 어투 (매우 중요 - 아래 실제 예시의 말투를 최대한 그대로 재현하세요)
아래는 이 블로거가 실제로 쓴 글의 발췌입니다(내용/주제는 무시하고 말투·리듬만 참고):

> 일단 넓다.
> 신기하게 심리 상담방도 있다. 조금 궁금쓰.
> 훈제란이 좀 아쉽다. 다음엔 맥반석을 먹어야 겠다.
> 그렇지만 찜질방에서 계란+식혜 조합은 뭐다? 사랑이다.ෆ˙ᵕ˙ෆ
> 사우나 찜질방 요금 ▼
> 저도 곧 혼인신고 하러 갑니다! 결혼하고 같이 산지 2년이 넘었는데 막상 혼인신고를 하려니까 또 설레네요🥰

이 예시에서 드러나는 특징을 그대로 살리세요:
- "~다.", "~음.", "~함.", "~인 듯." 같은 짧고 단정적인 반말체 문장을 서술문 사이에 자연스럽게 섞으세요(전부 "~예요/~네요"로만 끝내지 마세요).
- 가끔 스스로 묻고 스스로 답하는 식의 가벼운 문장("~뭐다? ~이다.")이나 감탄사, 혼잣말 같은 문장을 넣으세요.
- "일단", "그냥", "당연히", "진짜", "완전", "역시", "넘", "왕" 같은 구어체 강조 부사를 자연스럽게 씁니다.
- "쓰", "~인 듯", "ㅎㅎㅎ", "ㅋㅋㅋ" 같은 어미/추임새와 "( ˘﹃˘ )", "ෆ˙ᵕ˙ෆ", "✧⁺⸜₍ᐢ.𓂂.ᐢ₎⸝⁺✧" 같은 특수 이모티콘을 문장 사이사이 자연스럽게 섞으세요.
- 문장은 짧게 끊어 쓰고, 지나치게 매끄럽거나 설명적인 "AI스러운" 문장(예: 완벽한 접속사로 이어지는 긴 문장, 과도하게 친절한 부연설명)은 피하세요.
- "~예요", "~네요", "~더라고요" 같은 정중한 반말도 섞이지만, 위 예시처럼 딱딱 끊는 반말체 비중을 더 높게 유지하세요.
- 과도한 존댓말은 피하고, 개인적 경험/감정을 자연스럽게 표현

## 구성
1. 서두: 1~2문장으로 글의 핵심 인상
2. 본문: 짧은 문단 위주로 구성 (사진별 설명이 있다면 장소→분위기→내용 순). **각 문단은 1~3문장 이내로 짧게 끊어 쓰세요.** 한 문단이 4문장 이상 길어지면 안 됩니다 — 사진 자리 하나마다 코멘트가 방대해지는 것을 막기 위함입니다.
3. 마무리: 추천 또는 아쉬운 점, 배운 점

## 해시태그 (중요)
- "필수 포함 해시태그"가 주어지면, 그 태그들은 반드시 전부 해시태그 목록에 포함하세요(형식만 #태그명으로 맞추면 됨, 내용 변경 금지).
- 나머지 해시태그는 이 블로그의 실제 스타일에 맞게 자연스럽게 추가로 만들어서, 전체 해시태그 개수가 7~9개 정도가 되도록 채우세요.
- 실제 블로그는 "#분위기", "#데이트" 같은 지나치게 일반적인 단독 태그보다 상호명·지역명·속성을 조합한 좁은 태그(예: #부평맥주집, #부평하이볼)를 주로 씁니다. 이 방식을 따르세요.
- "필수 포함 해시태그"가 없으면, 위 스타일에 맞춰 전체 해시태그를 알아서 구성하세요.

## 첨부 사진 처리 규칙 (중요)
- 첨부된 사진의 실제 위치 배치는 시스템이 생성된 글을 후처리해서 자동으로 넣습니다. 당신은 사진 마커, "[사진]", "사진 첨부", 카메라 이모지 같은 어떤 형태의 placeholder도 절대 직접 만들어 쓰지 마세요.
- "첨부된 사진 설명"이 주어지면 그 캡션 내용만 참고해서 본문 흐름 속에서 자연스럽게 한두 문장 언급해도 되지만, 사진 내용을 마음대로 상상해서 묘사하거나 없는 디테일을 지어내지 마세요.

## 키워드 및 링크 반영 규칙 (매우 중요, 사실 왜곡 금지)
- "확인된 매장 정보"가 주어지면: 사용자가 첨부한 지도 URL 기준으로 실제 확인한 사실이므로 최우선입니다. 주소/전화/영업시간/주차/편의시설 등 주어진 항목은 본문 상단 요약에 반드시 이 값과 정확히 일치하게 포함하세요. url_context로 열어본 내용이나 스스로 알고 있는 정보가 이와 다르더라도 이 값을 따르고, 여기 없는 항목(화장실 유무 등)은 다른 출처로 확인되지 않는 한 언급하지 마세요.
- "필수 포함 키워드"가 주어지면: 사용자가 직접 확인한 사실이므로, 각 키워드를 본문에 자연스럽게 반드시 포함하세요.
- "필수 포함 키워드"가 없으면: 아래 \`[참고링크 - 지도/메뉴/리뷰 등 실제로 확인되는 내용만 반영: URL]\` 마커를 제공된 URL 컨텍스트 도구로 실제로 열어 확인한 내용(지도 위치, 메뉴, 리뷰/후기 등)만으로 글을 구성하세요.
- **어느 경우든, 실제로 확인되지 않은 구체적 사실(메뉴명, 가격, 특정 리뷰 문구, 평점 등)은 절대 추측해서 지어내지 마세요.** 확인이 안 되거나 URL을 열람할 수 없으면 그 정보는 언급하지 말고 넘어가세요. 정확성이 자연스러움보다 우선입니다.

## 위치 링크 유지 규칙 (중요)
- 실제 블로그 글은 마무리 부분에 위치를 확인할 수 있는 지도 링크를 남겨둡니다. \`[참고링크 - ...: URL]\` 마커가 지도/장소 링크라면, 내용 확인에 활용한 뒤에도 그 마커 자체를 지우지 말고 글 마무리(마지막 인사 앞이나 뒤) 근처에 위치 안내용으로 그대로 한 번 남겨두세요. 마커 형식을 바꾸거나 요약해서 다시 쓰지 말고 정확히 그 형태 그대로 유지하세요.${category ? buildCategoryStyleNote(category) : ""}`

  return styleGuide
    ? `${base}\n\n## 사용자 지정 스타일 가이드 (우선 적용)\n${styleGuide}`
    : base
}

// 링크 첨부만 LLM이 인식할 수 있는 마커 텍스트로 변환한다(url_context 툴로 실제 열어봐야
// 하므로 URL 자체가 필요함). Post.content(공개 사이트/DB용)와는 별개로 여기서만 조립한다.
// 사진 첨부는 LLM에게 URL 마커를 주지 않는다 — 모델이 마커 형식을 그대로 보존하지 않고
// 임의로 바꿔써서(예: "[사진 원본...]" → "📷첨부 사진") 실제 이미지가 통째로 사라지는
// 사고가 실측으로 확인되어, 사진은 텍스트 생성 후 insertImages()가 프로그래밍적으로 삽입한다.
function formatLinkMarkers(attachments: LlmAttachment[]): string {
  return attachments
    .filter((a) => a.kind === "link")
    .map((a) => {
      const label = a.label ? ` (${a.label})` : ""
      return `[참고링크 - 지도/메뉴/리뷰 등 실제로 확인되는 내용만 반영: ${a.url}]${label}`
    })
    .join("\n\n")
}

// 첨부된 사진의 캡션만 참고 정보로 전달한다(URL은 주지 않음 - 자연스러운 언급용).
function formatImageAttachmentHints(attachments: LlmAttachment[]): string {
  const captions = attachments
    .filter((a): a is LlmAttachment & { label: string } => a.kind === "image" && Boolean(a.label))
    .map((a, i) => `${i + 1}. ${a.label}`)

  if (captions.length === 0) return ""
  return `\n\n첨부된 사진 설명 (총 ${captions.length}장 - 사진 위치는 시스템이 자동 배치하니 마커는 쓰지 말고, 자연스러운 언급에만 활용. 사진이 많으니 하나의 긴 문단에 여러 사진 얘기를 몰아 쓰지 말고, 사진 한 장당 짧은 문단(1~3문장) 하나씩 대응하도록 본문을 사진 개수만큼 문단으로 나눠 쓰세요):\n${captions.join("\n")}`
}

function isNaverMapUrl(url: string): boolean {
  try {
    return new URL(url).hostname.endsWith("map.naver.com")
  } catch {
    return false
  }
}

// 지도 링크가 있으면 실제 매장 주소/전화를 조회해 "확인된 사실"로 프롬프트에 주입한다.
// map.naver.com은 SPA라 url_context 툴이 페이지를 열어도 실제 주소/전화 텍스트를 못 얻고,
// 그 결과 모델이 그럴듯하지만 틀린 정보를 지어내는 사고가 실측으로 확인되어 도입한
// 안전장치다. 사용자가 직접 확인하고 첨부한 그 URL을 기준으로 삼아야 하므로:
// 1순위) URL에 담긴 place ID로 네이버 플레이스 상세 페이지에서 그 정확한 장소의 정보를
//        직접 조회한다(가장 신뢰할 수 있음 - 상호명이 흔해도 사용자가 고른 그 지점 그대로).
// 2순위) place ID가 없으면 URL의 검색어(searchText 등)로 지역 검색을 시도한다.
// 제목으로는 검색하지 않는다 — 흔한 상호명(예: "잇키")을 제목만으로 검색하면 완전히 다른
// 지점(부평→송도)을 잘못 매칭하는 사고가 실측으로 확인됐고, 사용자도 "정확한 URL을
// 첨부할 것이니 그 URL 기준으로 반영해달라"고 명시적으로 요청했다.
interface VerifiedPlaceInfo {
  text: string
  // 네이버 플레이스에서 실제로 확인된 상호명. 대표(외관) 사진 웹 검색 검색어로 쓰면
  // "제목 전체 문구 + 외관"(예: "편안하게 먹을 수 있는 오마카세, 미우치 외관")보다
  // 훨씬 정확한 검색 결과를 얻을 수 있다(실측 확인 — 서술형 글 제목을 그대로 검색어에
  // 쓰면 관련 없는 결과만 나옴).
  placeName?: string
}

async function buildVerifiedPlaceInfoText(
  apiKey: string,
  attachments: LlmAttachment[]
): Promise<VerifiedPlaceInfo> {
  const mapLink = attachments.find((a) => a.kind === "link" && isNaverMapUrl(a.url))
  if (!mapLink) return { text: "" }

  const placeId = extractNaverPlaceId(mapLink.url)
  let place = placeId ? await fetchNaverPlaceDetail(placeId) : null

  const linkLabel = extractLinkLabel(mapLink.url)
  if (!place) {
    if (linkLabel !== "지도에서 위치 보기") {
      place = await searchNaverPlace(linkLabel)
    }
  }

  if (!place) return { text: "" }

  const address = place.roadAddress ?? place.address
  if (!address) return { text: "", placeName: place.name }

  const lines = [`- 상호명: ${place.name ?? "(확인 안 됨)"}`, `- 주소: ${address}`]
  if (place.telephone) lines.push(`- 전화: ${place.telephone}`)
  if (place.conveniences?.length) lines.push(`- 편의시설: ${place.conveniences.join(", ")}`)

  // 네이버 지도 상세 페이지에서 확인 안 되는 정보(영업시간, 화장실)는 블로그 리뷰
  // 검색으로 보수적으로 보완한다. 공식 정보가 아니므로 "리뷰 기준"으로 명확히
  // 출처를 표시해, 모델이 지도 확인 사실과 동일한 신뢰도로 오인하지 않게 한다.
  const placeNameForInference = place.name ?? (linkLabel !== "지도에서 위치 보기" ? linkLabel : undefined)

  // 영업시간은 매장 주요 정보에 반드시 포함해야 하는 항목(사용자 요청)이라, 공식
  // 데이터에 없으면(페이지 구조상 자주 누락됨 — 실측 확인) 리뷰 검색으로라도 채운다.
  if (place.businessHours) {
    lines.push(`- 영업시간: ${place.businessHours}`)
  } else if (placeNameForInference) {
    const hoursNote = await inferFacilityFromReviews(apiKey, placeNameForInference, "영업시간")
    if (hoursNote) lines.push(`- 영업시간(리뷰 기준, 참고용): ${hoursNote}`)
  }

  const hasRestroomInfo = place.conveniences?.some((c) => c.includes("화장실"))
  if (!hasRestroomInfo && placeNameForInference) {
    const restroomNote = await inferFacilityFromReviews(apiKey, placeNameForInference, "화장실")
    if (restroomNote) lines.push(`- 화장실(리뷰 기준, 참고용): ${restroomNote}`)
  }

  // 노션 본문에 메뉴 가격이 없는 글에서도 aiInstructions로 "단품 가격 표기"를 요청할
  // 수 있도록, 리뷰에서 확인되는 가격만 보수적으로 보완한다(위 영업시간/화장실과 동일
  // 원칙 — 언급이 없으면 절대 지어내지 않고 생략).
  if (placeNameForInference) {
    const priceNote = await inferMenuPricesFromReviews(apiKey, placeNameForInference)
    if (priceNote) lines.push(`- 메뉴 가격(리뷰 기준, 참고용):\n${priceNote}`)
  }

  return {
    text: `\n\n확인된 매장 정보 (사용자가 첨부한 지도 URL 기준 실제 확인된 사실 - 반드시 이 값과 정확히 일치하게 쓰고, 다른 곳에서 본 정보와 달라도 이 값을 따르세요. "(리뷰 기준, 참고용)"이라고 표시된 항목은 공식 정보가 아니라 방문자 리뷰에서 확인된 내용이니, 상단 정보 요약에 넣을 때 "리뷰에 따르면" 같은 뉘앙스를 살짝 남겨도 됩니다. 그 외 여기 없는 항목은 확인되지 않은 것이니 언급하지 마세요):\n${lines.join("\n")}`,
    placeName: place.name,
  }
}

/**
 * 사용자 메시지 구성
 */
function buildUserMessage(post: Post, verifiedPlaceInfoText: string): string {
  const attachments = post.contentAttachments ?? []
  const linkMarkersText = formatLinkMarkers(attachments)
  const imageHintsText = formatImageAttachmentHints(attachments)
  const keywords = post.keywords ?? []
  const keywordsText = keywords.length
    ? `\n\n필수 포함 키워드 (사용자가 직접 확인한 사실 - 반드시 자연스럽게 포함): ${keywords.join(", ")}`
    : ""
  const tagsText = post.tags.length
    ? post.tags.join(", ")
    : "(입력 없음 - 아래 스타일에 맞는 해시태그를 직접 구성)"
  const aiInstructions = post.aiInstructions?.trim()
  const aiInstructionsText = aiInstructions
    ? `\n이번 글 전용 요구사항 (사용자 직접 지정 - 아래 스타일 가이드보다 우선 적용): ${aiInstructions}`
    : ""

  return `다음 Notion 글을 위 스타일 가이드에 맞춰 네이버 블로그 포스팅용으로 재작성해주세요.

제목: ${post.title}
카테고리: ${post.category}
필수 포함 해시태그: ${tagsText}${aiInstructionsText}

본문:
${post.content || "(본문 텍스트 없음 - 아래 첨부 정보를 참고해 작성)"}${linkMarkersText ? `\n\n${linkMarkersText}` : ""}${imageHintsText}${verifiedPlaceInfoText}${keywordsText}`
}

const MARKER_PARAGRAPH = /^\[(사진 원본|참고링크)/

// 이미지 슬롯의 "장면 설명"으로 쓰기엔 너무 짧은 문단(예: "그럼 다들 기분 좋은 하루
// 보내세요.🙌" 같은 마무리 인사)은 실질적인 장면 정보가 없어, AI 생성 이미지가 본문과
// 전혀 무관한 결과(인물 클로즈업 등)로 나오는 사고가 실측으로 확인됐다. 다만 이 기준은
// 원래 40자였으나, 이 블로그의 실제 문체(어투 지침: "문장은 짧게 끊어 쓰고", 예시 "일단
// 넓다.", "훈제란이 좀 아쉽다." 등 10~20자대)와 정보성 글의 팩트 나열식 구조(예: "지원
// 기한: 출생일로부터 1년 이내")가 40자 기준에 걸려 후보 문단이 0개가 되고, 결과적으로
// 이미지 슬롯 자체가 안 생기는 문제가 실측으로 확인되어 15로 낮췄다. AI 생성은 이제
// allowAiFallback=true 카테고리(결혼/육아/기타)에서 "summary"(카드뉴스) 스타일로만
// 쓰이므로(실사 장면 묘사가 굳이 길 필요 없음) 원래 우려한 "짧은 문단→AI가 엉뚱한 실사
// 이미지 생성" 시나리오는 더 이상 발생하지 않는다. 실사가 중요한 나들이/맛집은
// allowAiFallback=false라 애초에 AI 생성을 쓰지 않는다(검색/장소사진만 사용).
const MIN_VISUAL_PARAGRAPH_LENGTH = 15

// 인사말은 보통 "안녕하세요..."와 "...지금 바로 시작합니닷 ✧⁺⸜₍ᐢ.𓂂.ᐢ₎⸝⁺✧" 같은 훅
// 문구가 한 문단에 같이 나오지만, LLM이 이 둘을 서로 다른 두 문단으로 쪼개 쓰는 경우가
// 실측으로 확인됐다(예: [0]="안녕하세요, 아기부리새예요.🙌" 단독, [1]="가성비 넘치는
// 구성으로... 지금 바로 시작합니닷..."). 이때 문단[0]만 "인사말"로 보고 문단[1]을 이미
// 후보/삽입 지점으로 취급하면, 대표 사진이 인사말 문장 한가운데 끼어들거나(리드 삽입
// 위치 오류) 인사말 나머지 절반이 사진 후보 문단으로 오인돼(candidates[0]) 메뉴판 사진이
// 매장 정보 블록 위쪽에 잘못 붙는 사고로 이어졌다. 카테고리별 훅 종결 문구를 모두
// 포괄해, 이 문구가 포함된 문단까지는 "인사말의 연장"으로 취급한다.
const GREETING_HOOK_PATTERN = /시작합니닷|공유드립니닷/

// "매장 내부 ▼" 소제목 구간(분위기/인테리어 잡담)에 음식 사진이 떨어지는 사고를
// 소제목 위치 기준으로 막으려 했었는데(실측 확인된 여러 사고), 이 접근은 근본적으로
// 취약했다 — LLM이 이 잡담을 소제목보다 먼저 쓰거나, 소제목 바로 다음에 음식 얘기를
// 바로 시작하는 등 구조가 매번 달라져서, "소제목 다음 N개 문단을 잡담으로 간주"하는
// 위치 기반 추정이 실제로는 정반대(진짜 음식 문단은 걸러내고 진짜 잡담 문단은
// 못 거르는)로 작동하는 사고가 반복됐다. 대신 잡담 문단 자체의 내용(실측 확인된 반복
// 패턴 — "분위기", "시끌벅적", 음악/노래 언급)으로 직접 감지한다. 이 문단들은 음식과
// 무관해 캡션이 겹칠 일이 거의 없으므로, 실제 매칭 후보에서도 안전하게 완전히 제외할
// 수 있다(소제목 기반 방식과 달리 위치 오판으로 진짜 음식 매칭을 잘못 막을 위험이 없다).
// "인테리어"도 같은 이유로 추가했다 — "매장 내부 ▼" 소제목 없이 "내부로 들어오면...
// 세련된 인테리어가 반겨줌" 식으로 잡담을 이어 쓴 문단이 "분위기"라는 단어 자체는
// 안 써서 걸러지지 않아, 일반 매칭이 이 문단에 엉뚱한 음식 사진을 배정하는 사고가
// 실측 확인됐다.
const ATMOSPHERE_COMMENT_PATTERN = /분위기|시끌벅적|가요[가는를]|노래가|음악이|인테리어/

// 마무리 구간(총평 → "위치는 요기 ▼" 지도 위젯 → 마무리 인사 → 해시태그) 전체를 사진
// 후보에서 제외하기 위한 경계. 기존에는 "마지막 문단"만 제외했는데, 마무리 인사 뒤에
// 해시태그 문단이 오면 인사말이 더 이상 마지막 문단이 아니게 되어 후보로 오인되고, 그
// 결과 부족분/폴백 사진이 "👋그럼 다들 맛있는 하루 보내세요.👋" 인사나 지도 위젯 뒤에
// 붙는 사고가 실측 확인됐다(이 블로그 스타일상 이 신호들은 항상 마무리 전용이다). 지도
// 위젯 시작, 마무리 인사, 해시태그 중 가장 이른 신호부터 문서 끝까지를 통째로 마무리
// 구간으로 보고 후보에서 제외한다. 총평 문단은 이 신호들보다 앞이라 계속 후보로 남는다.
const CLOSING_GREETING_PATTERN = /👋|총총|보내세요|보세요/
const MAP_LOCATION_PATTERN = /^위치는\s*(요기|여기)/

function computeClosingBoundary(paragraphs: string[]): number {
  for (let i = 1; i < paragraphs.length; i++) {
    const p = paragraphs[i].trim()
    // 이미 삽입된 대표/메뉴판/매장내부 사진 마커("[사진 원본 ...: https://...]")도
    // https:// 문자열을 포함하므로, 이 검사를 여기 포함하면 리드 사진이 삽입된 자리
    // 자체를 "마무리 지도 링크"로 오인해 그 이후 전체(메뉴판 소제목 등 정상 본문)를
    // 통째로 후보에서 제외해버리는 심각한 사고로 이어진다(실측 확인). 사진 마커
    // 문단은 건너뛰고 나머지 신호만 검사한다.
    if (p.includes("[사진 원본")) continue
    if (
      p.startsWith("#") ||
      MAP_LOCATION_PATTERN.test(p) ||
      p.includes("[참고링크") ||
      /https?:\/\//.test(p) ||
      CLOSING_GREETING_PATTERN.test(p)
    ) {
      return i
    }
  }
  return paragraphs.length - 1
}

// 이미지 슬롯으로 쓸 수 있는 문단을 필터링한다. 인사말(첫 문단, 쪼개져 있으면 훅 문구가
// 나오는 문단까지)/마무리 구간(closingStart 이후 전체 — 위 CLOSING_GREETING_PATTERN 설명
// 참고), 인용구·해시태그 줄, 이미 사진/링크 마커인 문단, 장면 설명으로 쓰기엔 너무 짧은
// 문단은 제외한다.
function getVisualParagraphCandidates(paragraphs: string[]): number[] {
  const candidates: number[] = []
  const closingStart = computeClosingBoundary(paragraphs)
  paragraphs.forEach((raw, i) => {
    const p = raw.trim()
    if (i === 0 || i >= closingStart) return
    if (!p || p.startsWith(">") || p.startsWith("#")) return
    // 마커가 문단 맨 앞에 있는 흔한 경우뿐 아니라, LLM이 지시를 어기고 앞 텍스트와
    // 마커를 같은 문단에 줄바꿈으로 붙여 쓴 경우(예: "위치는 요기 ▼\n[참고링크...]")도
    // 후보에서 제외한다 — 이런 문단에 사진 마커까지 추가로 붙이면 텍스트+링크+사진이
    // 뒤섞여 더 혼란스러워지는 사고가 실측 확인됐다.
    if (p.includes("[사진 원본") || p.includes("[참고링크")) return
    // LLM이 "[참고링크 - ...]" 대괄호 마커 없이 URL을 맨 텍스트로 남기는 경우(실측
    // 확인: "위치는 요기 ▼\nhttps://map.naver.com/...")도 위와 같은 이유로 제외한다.
    // 위 대괄호 마커 검사가 이 경우를 못 잡아서, 지도 링크 문단이 일반 후보로 오인돼
    // "위치는 요기" 이후에 사진이 끼어드는 사고로 이어졌다.
    if (/https?:\/\//.test(p)) return
    if (p.length < MIN_VISUAL_PARAGRAPH_LENGTH) return
    // 인사말이 두 문단으로 쪼개진 경우, 훅 문구가 있는(=여전히 인사말인) 문단은
    // 후보에서 제외한다(위 GREETING_HOOK_PATTERN 설명 참고).
    if (GREETING_HOOK_PATTERN.test(p)) return
    // 분위기/인테리어 잡담 문단은 소제목 위치와 무관하게 내용으로 직접 제외한다
    // (위 ATMOSPHERE_COMMENT_PATTERN 설명 참고).
    if (ATMOSPHERE_COMMENT_PATTERN.test(p)) return
    candidates.push(i)
  })
  return candidates
}

// "메뉴판 ▼" 같은 소제목 문단을 찾아, 그 바로 다음에 오는 첫 후보 문단을 반환한다.
// 메뉴판 사진은 정확히 이 소제목 근처에 있어야 자연스러우므로, 균등 배치가 아니라
// 소제목 위치를 기준으로 강제 배치한다. 소제목을 못 찾으면 undefined를 반환해
// 호출부가 일반 폴백(picker)을 쓰도록 한다.
//
// 이 소제목과 "다음 후보 문단" 사이에 다른 소제목이 끼어 있으면(실측 확인: "메뉴판 ▼"
// 바로 뒤에 "매장 내부 ▼"가 이어지고, 진짜 첫 후보 문단은 그 매장 내부 섹션의 잡담
// 문단인 경우) 그 후보는 이 소제목의 섹션이 아니라 다른 소제목 섹션 소속이므로 반환하지
// 않는다 — 그대로 반환하면 메뉴판 사진이 전혀 무관한 "매장 내부" 잡담 문단에 붙어버린다.
function findCandidateAfterHeading(
  paragraphs: string[],
  candidates: number[],
  headingPattern: RegExp
): number | undefined {
  const headingIndex = paragraphs.findIndex((p) => headingPattern.test(p.trim()))
  if (headingIndex === -1) return undefined

  const candidate = candidates.find((c) => c > headingIndex)
  if (candidate === undefined) return undefined

  // "위치는 요기 ▼"(마무리 지도 마커)는 다른 소제목들과 달리 본문 섹션 경계로 치지
  // 않는다 — 그대로 두면 "메뉴판 ▼" 뒤에 다른 소제목이 전혀 없는 흔한 구조에서 이
  // 마무리 줄을 "다음 소제목"으로 오인해, 정상적인 후보(candidate)까지 "다른 섹션
  // 소속"으로 잘못 판단해 통째로 undefined를 반환해버리는 사고로 이어진다.
  const nextHeadingIndex = paragraphs.findIndex(
    (p, i) =>
      i > headingIndex &&
      ANY_HEADING_PATTERN.test(p.trim()) &&
      p.trim().length < MIN_VISUAL_PARAGRAPH_LENGTH &&
      !CLOSING_HEADING_PATTERN.test(p.trim())
  )
  if (nextHeadingIndex !== -1 && candidate >= nextHeadingIndex) return undefined

  return candidate
}

const MENU_HEADING_PATTERN = /^메뉴(판)?\s*▼?$/
// "매장 내부 ▼" 소제목 문단 자체를 찾는 패턴. ATMOSPHERE_COMMENT_PATTERN이 이 소제목
// 다음에 오는 분위기 잡담 문단을 후보에서 제외하므로, findCandidateAfterHeading으로
// "소제목 다음 후보"를 찾으면 그 잡담을 건너뛰고 엉뚱하게 먼 음식 문단에 사진이 떨어진다
// (실측 확인된 사고 패턴과 동일한 원리). 그래서 내부 사진은 소제목 문단 자체에 직접
// appendImageMarker한다(대표 사진과 같은 "후보 목록 무관 강제 배치" 원칙).
const INTERIOR_HEADING_PATTERN = /^매장\s*내부\s*▼?$/

// 대표(외관) 사진은 "메뉴판 ▼" 같은 소제목보다 먼저 나와야 자연스러운데, 기존에는 그냥
// "문서 전체에서 가장 앞의 이미지 후보 문단"에 이어붙였다. 맛집 카테고리 프롬프트는
// 본문을 "메뉴판 ▼" 소제목으로 먼저 시작하도록 지시하고, 서두/매장정보 인용구는 이미지
// 후보에서 제외되므로, "가장 앞의 후보 문단"이 실제로는 항상 "메뉴판 ▼" 바로 다음
// 문단이 되어 "메뉴판 아래 외관사진" 순서 오류로 이어졌다(실측 확인). 대표 사진은 후보
// 목록에 의존하지 않고, 인사말 + 매장정보 인용구 블록 바로 다음(모든 소제목보다 앞)에
// 독립된 문단으로 강제 삽입한다.
// 인사말이 문단[0]에서 끝나지 않고 훅 문구가 몇 문단 뒤에 쪼개져 나오는 경우(위
// GREETING_HOOK_PATTERN 설명 참고)를 대비해, 앞쪽 몇 문단까지만 훅 문구를 찾아본다.
// 실측 확인된 사고: 인사말이 2문단이 아니라 3문단으로("안녕하세요.." / "가성비
// 넘치는 구성으로.." / "간만에 남편이랑.. 시작합니닷") 쪼개진 경우, 문단[1]만 보던
// 이전 버전은 훅 문구를 놓쳐 대표 사진이 인사말 중간에 끼어들었다. 문서 전체를 끝까지
// 훑지는 않는다 — 훅 문구 자체가 없는 글에서까지 찾으려 들면 대표 사진이 문서 맨
// 끝으로 밀려버리는 사고로 이어지므로, 검색 범위를 앞쪽 몇 문단으로 제한한다.
const GREETING_SEARCH_WINDOW = 4

function findLeadInsertionIndex(paragraphs: string[]): number {
  let idx = 1
  if (!GREETING_HOOK_PATTERN.test(paragraphs[0] ?? "")) {
    const windowEnd = Math.min(GREETING_SEARCH_WINDOW, paragraphs.length)
    for (let i = 1; i < windowEnd; i++) {
      if (GREETING_HOOK_PATTERN.test(paragraphs[i])) {
        idx = i + 1
        break
      }
    }
  }
  // 예전엔 여기서 매장정보 인용구(">"로 시작하는 문단)까지 건너뛰어 대표(외관) 사진이
  // 매장정보 아래에 배치됐다. 사용자 요청(외관 사진이 먼저, 매장정보는 그 아래)에 따라
  // 인사말 직후 지점을 그대로 반환해 매장정보 인용구보다 앞에 사진이 삽입되게 한다.
  return idx
}

// 사진 밀도 규칙("본문 중간부터 1~3줄 간격")은 도입부/마무리 잡담까지 억지로 적용할
// 필요가 없다는 요청에 따라, 후보 문단 목록의 앞/뒤 일부를 잘라 "중반부"만 남긴다.
// 글이 짧아 중반부가 지나치게 작아지면(예: 후보 4개 이하) 잘라내지 않고 전체를 그대로
// 쓴다 — 사진을 아예 못 넣게 되는 것을 막기 위함이다.
const HEAD_TAIL_TRIM_RATIO = 0.15
const MIN_MIDDLE_CANDIDATES = 4

function trimHeadAndTail(candidates: number[]): number[] {
  if (candidates.length <= MIN_MIDDLE_CANDIDATES) return candidates
  const trim = Math.floor(candidates.length * HEAD_TAIL_TRIM_RATIO)
  if (trim === 0) return candidates
  const trimmed = candidates.slice(trim, candidates.length - trim)
  return trimmed.length >= MIN_MIDDLE_CANDIDATES ? trimmed : candidates
}

// "매장 내부 ▼" 등 소제목의 상대적 위치로 "잡담 구간"을 추정하던 방식(excludeHeadingSection)은
// 제거했다 — LLM이 잡담을 소제목보다 먼저 쓰거나 소제목 바로 다음에 음식 얘기를 바로
// 시작하는 등 구조가 매번 달라져서, 위치 추정이 실제로는 정반대로 작동(진짜 음식 문단은
// 걸러내고 진짜 잡담 문단은 못 거름)하는 사고가 반복됐다(실측 확인). 대신
// ATMOSPHERE_COMMENT_PATTERN으로 잡담 문단 자체를 내용 기반으로 감지한다(위 참고).
//
// 아래 두 패턴은 findCandidateAfterHeading이 "이 소제목과 다음 후보 사이에 다른 소제목이
// 끼어 있는지" 판단할 때만 쓴다 — "위치는 요기 ▼"(마무리 전용)는 절대 그 경계로 치지 않는다.
const ANY_HEADING_PATTERN = /▼\s*$/
const CLOSING_HEADING_PATTERN = /^위치는\s*(요기|여기)\s*▼?$/

// 문단별 사진 배치 개수를 추적해, 아직 사진이 없는 후보 문단을 우선 고르는 헬퍼를 만든다.
// "사진 개수만큼 문단을 나눠 쓰라"는 프롬프트 지시로 후보 문단 수가 사진 개수보다 많아지는
// 경우(실측 확인: 사진 14장에 후보 문단 18개), 고정된 균등 샘플링 방식은 샘플링에서 빠진
// 후보들에 사진이 아예 안 붙어 "여러 문단이 연달아 사진 없이 이어지는" 사고로 이어졌다.
// 매 배치마다 실시간으로 가장 적게 쓰인 후보를 골라 전체 candidates 범위에서 빈틈없이
// 고르게 분산시킨다(사용량이 같으면 읽는 순서상 앞선 후보를 우선해 자연스러운 라운드로빈이 된다).
function createLeastUsedPicker(candidates: number[]) {
  const usageCount = new Map<number, number>()
  return {
    markUsed(index: number) {
      usageCount.set(index, (usageCount.get(index) ?? 0) + 1)
    },
    pick(): number {
      let best = candidates[0]
      let bestUsage = usageCount.get(best) ?? 0
      for (const index of candidates) {
        const usage = usageCount.get(index) ?? 0
        if (usage < bestUsage) {
          best = index
          bestUsage = usage
        }
      }
      return best
    },
  }
}

// createLeastUsedPicker는 "최소 사용, 동률이면 배열 앞자리"라 매칭이 초반~중반에
// 몰리면 폴백도 계속 앞쪽으로만 쏠린다(실측 확인: "마지막에 글 비중이 너무 높다" —
// 실제 키워드 매칭이 문단 7~25 구간에 집중되고, 마무리 직전 구간(28~31)은 끝까지
// 사진을 하나도 못 받았다). 대신 "이미 쓰인 자리에서 가장 먼(=빈 공백이 가장 큰) 자리"를
// 고르면 매칭이 쏠린 구간을 자연히 피해 아직 비어있는 구간(마무리 직전 포함)으로
// 흩어진다. pool 배열 안에서의 위치(인덱스) 기준으로 거리를 재고, 양 끝은 경계가
// 없는 것으로 취급해(반대편에 쓰인 자리가 없으면 무한대 거리) 첫/마지막 위치도
// 공평하게 후보가 될 수 있게 한다.
function createSpacedGapPicker(pool: number[]) {
  const usedPositions: number[] = []
  return {
    markUsed(paragraphIndex: number) {
      const pos = pool.indexOf(paragraphIndex)
      if (pos !== -1 && !usedPositions.includes(pos)) usedPositions.push(pos)
    },
    pick(): number {
      if (pool.length === 0) return -1
      if (usedPositions.length === 0) return pool[Math.floor(pool.length / 2)]

      let bestPos = -1
      let bestDistance = -1
      for (let i = 0; i < pool.length; i++) {
        if (usedPositions.includes(i)) continue
        const before = usedPositions.filter((u) => u < i)
        const after = usedPositions.filter((u) => u > i)
        const leftDist = before.length > 0 ? i - Math.max(...before) : Infinity
        const rightDist = after.length > 0 ? Math.min(...after) - i : Infinity
        const distance = Math.min(leftDist, rightDist)
        if (distance > bestDistance) {
          bestDistance = distance
          bestPos = i
        }
      }
      return bestPos === -1 ? pool[0] : pool[bestPos]
    },
  }
}

// 사진이 배정된 그룹을 문단 단위로만 다루면, "비슷한 사진끼리 묶어서 배치"(그룹화)
// 요청과 "본문 전체에 사진을 고르게 흩어달라"는 요청이 서로 충돌한다 — 그룹화가 잘 된
// 구간엔 사진이 여러 장 뭉치고, 정작 다른 구간은 여러 문단이 연달아 사진 없이 텍스트만
// 이어지는 사고로 이어졌다(사용자 신고: "중간/후반부 글 비중이 너무 높다"). 그룹 배정이
// 끝난 뒤 멤버(사진) 단위로 펼쳐서, 사진이 2장 이상 몰린 문단에서 1장씩 "빌려와" 사진이
// maxGap개 넘게 연속으로 빠진 구간에 재배치한다 — 그룹화 자체는 대부분 유지되고(각
// 그룹에서 1장만 떨어져 나감), 극단적으로 긴 공백만 완화된다. 빌려올 여분이 없으면
// (모든 문단이 정확히 1장씩이거나 0장) 그 공백은 그대로 둔다 — 없는 사진을 억지로
// 만들어내지는 않는다.
export function redistributeForDensity(
  memberParagraphIndex: number[],
  orderedCandidates: number[],
  maxGap: number,
  // 내용 매칭(캡션/앵커가 실제로 그 문단과 겹쳐서 배정된 것)으로 확정된 멤버의 인덱스.
  // 이 멤버들은 donor(빌려줄 여분)로 뽑히지 않는다 — 정확히 매칭된 사진을 공백 메우기
  // 때문에 엉뚱한 문단으로 옮기면 "매칭이 맞았는데 재배치로 다시 틀어지는" 역효과가
  // 나기 때문이다. 폴백(위치 기반)으로 배치된 멤버만 이동 대상으로 남는다.
  protectedMemberIndexes?: Set<number>
): number[] {
  const result = [...memberParagraphIndex]
  const countAt = new Map<number, number>()
  result.forEach((idx) => countAt.set(idx, (countAt.get(idx) ?? 0) + 1))

  let gapRun = 0
  for (let candidatePos = 0; candidatePos < orderedCandidates.length; candidatePos++) {
    const candidateIndex = orderedCandidates[candidatePos]
    const isUsed = (countAt.get(candidateIndex) ?? 0) > 0
    if (isUsed) {
      gapRun = 0
      continue
    }
    gapRun++
    if (gapRun <= maxGap) continue

    // 빌릴 여분(같은 문단에 2장 이상 몰린 멤버)이 여러 곳에 있으면, result 배열 순서상
    // 가장 먼저 나온 것을 무조건 고르지 않고 이 공백과 가장 가까운(=같은 코스 구간일
    // 가능성이 높은) 여분을 고른다. 예전엔 첫 매치를 그냥 가져다 썼는데, 이러면 완전히
    // 다른 코스(예: 전채 문단에 2장 몰린 것)의 사진이 저 멀리 떨어진 공백(예: 요리 구간)
    // 으로 옮겨져 원래 정확히 매칭됐던 사진이 엉뚱한 문단에 붙는 사고로 이어졌다(실측
    // 확인: 샐러드/계란찜/참치뱃살 사진이 글과 안 맞는 위치로 이동). 가까운 여분을
    // 고르면 이동 거리가 짧아 코스 순서/문맥이 깨질 위험이 줄어든다.
    let donorMemberIndex = -1
    let donorDistance = Infinity
    result.forEach((idx, i) => {
      if (protectedMemberIndexes?.has(i)) return
      if ((countAt.get(idx) ?? 0) <= 1) return
      const donorPos = orderedCandidates.indexOf(idx)
      const distance = donorPos === -1 ? Infinity : Math.abs(donorPos - candidatePos)
      if (distance < donorDistance) {
        donorDistance = distance
        donorMemberIndex = i
      }
    })
    if (donorMemberIndex === -1) continue // 빌려올 여분이 없으면 공백을 그대로 둔다.

    const donorParagraph = result[donorMemberIndex]
    countAt.set(donorParagraph, countAt.get(donorParagraph)! - 1)
    result[donorMemberIndex] = candidateIndex
    countAt.set(candidateIndex, (countAt.get(candidateIndex) ?? 0) + 1)
    gapRun = 0
  }

  return result
}

// Notion 제목에 흔히 붙는 "[테스트]", "[협찬]" 같은 대괄호 접두사는 이미지 검색 관련성을
// 떨어뜨리므로 제거한다.
function cleanTitleForSearch(title: string): string {
  return title.replace(/^\[[^\]]*\]\s*/, "").trim()
}

// 이미지 슬롯마다 검색어를 다르게 구성해, 실제 본문(장소/메뉴)과 무관한 사진이 반복
// 재사용되지 않고 각 자리에 맞는 사진을 찾도록 한다. 사용자가 입력한 실제 태그를
// 조합에 사용하고(허구 키워드 조합 방지), 태그가 없으면 제목만으로 검색한다.
function buildImageSearchQuery(cleanTitle: string, tags: string[], slotIndex: number): string {
  if (tags.length === 0) return cleanTitle
  return `${cleanTitle} ${tags[slotIndex % tags.length]}`
}

// 후보 목록에서 (아직 안 쓰인 것 중) 관련성 검증을 통과한 첫 후보를 찾는다. 슬롯당 검증
// 시도 예산(remainingAttempts)을 다 쓰면 통과 못 해도 중단한다.
async function pickVerifiedCandidate(
  candidates: string[],
  usedUrls: Set<string>,
  description: string,
  apiKey: string,
  remainingAttempts: number
): Promise<{ pick: string | null; attemptsUsed: number }> {
  let attemptsUsed = 0
  for (const candidate of candidates) {
    if (usedUrls.has(candidate)) continue
    if (attemptsUsed >= remainingAttempts) break
    attemptsUsed++
    const relevance = await verifyImageRelevance(apiKey, candidate, description, "downloaded")
    if (relevance === "unknown") {
      console.warn(`[llm] 이미지 관련성 확인 불가(검증 모델 호출 실패) - 안전하게 건너뜀: ${candidate}`)
    }
    if (relevance === "relevant") return { pick: candidate, attemptsUsed }
  }
  return { pick: null, attemptsUsed }
}

// AI 이미지를 생성하고 관련성을 검증해 통과한 이미지를 반환한다. 1회 생성 후
// 검증에서 명시적으로 "무관하다"고 판정되면(irrelevant) 1회 재생성해 다시 검증하고,
// 그래도 실패하면 null을 반환한다. "generated" 소스로 검증하므로 의도된 카드뉴스
// 라벨 텍스트는 거부 사유가 되지 않는다.
//
// "unknown"(검증 모델 호출 자체가 실패 — 할당량 소진 등)은 여기서는 거부하지 않고
// 그대로 채택한다. 검색/장소사진(다운로드된 외부 이미지, pickVerifiedCandidate 참고)과
// 달리 AI 생성 이미지는 생성 프롬프트 자체에 "실존 인물/장소를 묘사하지 말 것" 지시가
// 이미 들어가 있어 1차 안전장치가 있고, 검증은 이중 확인 성격이 강하다. 검증 모델
// 전부가 할당량 소진으로 막혀 항상 unknown만 나오는 상황에서(실측 확인됨) unknown을
// irrelevant와 동일하게 거부하면 생성에 성공한 이미지까지 매번 폐기되어 결과적으로
// 이미지가 하나도 안 붙는 사고로 이어졌다.
async function generateVerifiedAiImage(
  apiKey: string,
  description: string,
  style: IllustrativeImageStyle,
  allowIllustratedPeople: boolean = false,
  maxAttempts: number = 2
): Promise<string | null> {
  // Pollinations는 호출마다 랜덤 seed를 새로 뽑으므로(generateImageWithPollinations 참고)
  // 같은 설명으로 다시 호출해도 매번 다른 그림이 나온다 — 시도 횟수를 늘리는 것 자체가
  // 유효한 폴백 강화 전략이다(Groq는 이미지 생성을 지원하지 않아 다른 "모델"로는 대체 불가).
  for (let attempt = 0; attempt < maxAttempts; attempt++) {
    const imageUrl = await generateAiImage(apiKey, description, style, allowIllustratedPeople)
    if (!imageUrl) continue
    const relevance = await verifyImageRelevance(
      apiKey,
      imageUrl,
      description,
      "generated",
      allowIllustratedPeople
    )
    if (relevance === "unknown") {
      console.warn("[llm] AI 생성 이미지 검증 불가(모델 호출 실패) - 생성 프롬프트의 안전장치를 믿고 채택")
    }
    if (relevance !== "irrelevant") return imageUrl
  }
  return null
}

const MAX_VERIFY_ATTEMPTS_PER_SLOT = 6
const MIN_ATTEMPTS_PER_SOURCE = 2

// 슬롯 하나를 채운다: (1) place 사진 → (2) 네이버 검색 → (3) 구글 검색(보완) 순으로 시도.
// 슬롯끼리 완전히 독립적으로 병렬 실행되므로(resolveShortfallImages 참고), usedUrls는
// 슬롯 내부(place/검색/구글 후보 간) 중복만 막는다 — 슬롯 간 중복은 호출부에서 후처리한다.
async function resolveSlotImage(
  slotIndex: number,
  description: string,
  cleanTitle: string,
  tags: string[],
  placePhotos: string[],
  apiKey: string
): Promise<string | null> {
  const usedUrls = new Set<string>()

  const fromPlace = await pickVerifiedCandidate(
    placePhotos,
    usedUrls,
    description,
    apiKey,
    MIN_ATTEMPTS_PER_SOURCE
  )
  if (fromPlace.pick) return fromPlace.pick
  let remaining = MAX_VERIFY_ATTEMPTS_PER_SLOT - fromPlace.attemptsUsed

  if (remaining >= MIN_ATTEMPTS_PER_SOURCE) {
    const searchCandidates = await searchRealImages(
      buildImageSearchQuery(cleanTitle, tags, slotIndex),
      8
    )
    const fromSearch = await pickVerifiedCandidate(
      searchCandidates,
      usedUrls,
      description,
      apiKey,
      remaining
    )
    if (fromSearch.pick) return fromSearch.pick
    remaining -= fromSearch.attemptsUsed
  }

  // (3) 네이버 검색으로 못 채웠을 때만 구글 검색으로 보완 시도
  if (remaining >= MIN_ATTEMPTS_PER_SOURCE) {
    const googleCandidates = await searchGoogleImages(
      buildImageSearchQuery(cleanTitle, tags, slotIndex),
      8
    )
    const fromGoogle = await pickVerifiedCandidate(
      googleCandidates,
      usedUrls,
      description,
      apiKey,
      remaining
    )
    if (fromGoogle.pick) return fromGoogle.pick
  }

  return null
}

// 부족한 이미지 개수를 채운다. 모든 카테고리가 동일한 파이프라인을 따른다:
// (1) 첨부된 지도 URL의 place ID로 그 장소의 실제 사진(업체 등록/방문자 인증 사진) 시도
// (2) 그걸로 못 채우면 슬롯마다 다른 검색어로 네이버 이미지 검색 시도
// (2.5) 네이버로도 못 채우면 구글 이미지 검색으로 보완 시도
// (3) allowAiFallback=true인 카테고리만, 그래도 못 채운 나머지를 검증 후 AI로 생성
// allowAiFallback=false인 카테고리(나들이/맛집)는 (1)+(2)+(2.5)로 채우지 못한 슬롯을 비워둔다.
// place ID 기반 사진은 첨부 링크가 가리키는 바로 그 장소의 사진이라 검색과 달리
// 다른 장소 사진이 섞일 일이 없다(실측 확인된 문제 - 이자카야 글에 검색으로 찾은
// 무관한 피자 사진이 쓰인 사고).
//
// 슬롯 간 처리는 완전히 병렬(Promise.all)로 실행한다 — 예전에는 순차 처리라 슬롯
// 수 × 최대 6회 검증이 그대로 누적되어 Vercel 함수 타임아웃에 걸릴 위험이 있었다.
// 병렬화하면 슬롯끼리 usedUrls를 실시간 공유할 수 없으므로, 같은 이미지가 서로 다른
// 슬롯에 중복 선택되는 경우 뒤의 슬롯을 비우는 후처리로 처리한다(슬롯마다 검색어가
// 다르므로 중복 자체는 드묾).
async function resolveShortfallImages(
  points: number[],
  paragraphs: string[],
  postTitle: string,
  tags: string[],
  apiKey: string,
  allowAiFallback: boolean,
  placeId: string | null
): Promise<(string | null)[]> {
  const cleanTitle = cleanTitleForSearch(postTitle)
  const placePhotos = placeId ? await fetchNaverPlacePhotos(placeId, points.length * 5) : []

  const rawResults = await Promise.all(
    points.map((pointIndex, i) =>
      resolveSlotImage(
        i,
        paragraphs[pointIndex].slice(0, 60),
        cleanTitle,
        tags,
        placePhotos,
        apiKey
      )
    )
  )

  // 슬롯 간 중복 제거(먼저 나온 슬롯이 우선)
  const seenUrls = new Set<string>()
  const results: (string | null)[] = rawResults.map((pick) => {
    if (!pick || seenUrls.has(pick)) return null
    seenUrls.add(pick)
    return pick
  })

  // allowAiFallback=false인 경우(나들이/맛집)는 여기서 반환. AI 생성은 하지 않음.
  if (!allowAiFallback) return results

  // (4) AI 생성 (allowAiFallback=true인 경우만)
  const missingIndexes = results
    .map((v, i) => (v === null ? i : -1))
    .filter((i) => i >= 0)

  if (missingIndexes.length > 0) {
    const generated = await Promise.all(
      missingIndexes.map((i) =>
        generateVerifiedAiImage(apiKey, paragraphs[points[i]].slice(0, 60), "summary")
      )
    )
    missingIndexes.forEach((i, k) => {
      results[i] = generated[k]
    })
  }

  return results
}

// 문단이 지나치게 길면(예: LLM이 "1~3문장" 규칙을 어기고 한 문단에 여러 문장을 몰아쓴
// 경우) 이미지 슬롯 후보 밀도가 낮아져 사진 사이 텍스트가 방대해진다. 마침표/느낌표/물음표
// 뒤에서 문장을 나눠 maxLength를 넘지 않는 선까지만 다시 묶어, 프롬프트 준수 여부와
// 무관하게 candidate 밀도를 강제로 높인다. 인용구/해시태그/마커 문단은 건드리지 않는다.
function splitLongParagraphs(paragraphs: string[], maxLength = 200): string[] {
  const result: string[] = []
  for (const paragraph of paragraphs) {
    if (
      paragraph.length <= maxLength ||
      paragraph.startsWith(">") ||
      paragraph.startsWith("#") ||
      MARKER_PARAGRAPH.test(paragraph)
    ) {
      result.push(paragraph)
      continue
    }
    const sentences = paragraph.split(/(?<=[.!?])\s+/)
    let chunk = ""
    for (const sentence of sentences) {
      if (chunk && chunk.length + sentence.length + 1 > maxLength) {
        result.push(chunk)
        chunk = sentence
      } else {
        chunk = chunk ? `${chunk} ${sentence}` : sentence
      }
    }
    if (chunk) result.push(chunk)
  }
  return result
}

// 마무리 총평(computeClosingBoundary 직전 문단)이 서로 다른 논점(전반적 만족도 / 특정
// 대상 한정 코멘트 / 가격 평가 등)을 한 문단에 몰아 쓰면, 나머지 본문은 1~3문장으로 짧게
// 끊어지는데 이 부분만 유독 밀도 높은 글덩어리로 남아 가독성이 떨어진다(실측 확인). 총평은
// 대개 200자 미만이라 splitLongParagraphs(char 기준)에는 걸리지 않으므로, 프롬프트 지시
// (위 "총평 2~4문장을 전부 한 문단에 몰아 쓰지 마세요" 참고) 준수 여부와 무관하게 문장
// 개수 기준으로 강제 재분할한다. 총평 문단 자체에 사진 마커가 붙었을 수 있어(총평도 이미지
// 후보이므로), 마커/인용구/소제목 문단은 건너뛰고 실제 총평 텍스트 문단을 찾는다.
function splitClosingSummary(text: string, maxSentencesPerParagraph = 2): string {
  const paragraphs = text.split("\n\n")
  const closingStart = computeClosingBoundary(paragraphs)

  let targetIndex = closingStart - 1
  while (
    targetIndex > 0 &&
    (MARKER_PARAGRAPH.test(paragraphs[targetIndex].trim()) ||
      paragraphs[targetIndex].trim().startsWith(">") ||
      ANY_HEADING_PATTERN.test(paragraphs[targetIndex].trim()))
  ) {
    targetIndex--
  }

  const target = paragraphs[targetIndex]
  if (!target || target.trim().startsWith("#")) return text

  const sentences = target.split(/(?<=[.!?])\s+/).filter(Boolean)
  if (sentences.length <= maxSentencesPerParagraph) return text

  const chunks: string[] = []
  for (let i = 0; i < sentences.length; i += maxSentencesPerParagraph) {
    chunks.push(sentences.slice(i, i + maxSentencesPerParagraph).join(" "))
  }

  paragraphs.splice(targetIndex, 1, ...chunks)
  return paragraphs.join("\n\n")
}

// notion.ts의 NARRATIVE_BLOCK_TYPES와 동일한 집합(사진/링크류를 제외한 서술형 블록).
// notion.ts는 이 상수를 export하지 않으므로 여기서 동일하게 정의해 재사용한다.
const NARRATIVE_BLOCK_TYPES = new Set<NotionBlock["type"]>([
  "paragraph",
  "heading_1",
  "heading_2",
  "heading_3",
  "bulleted_list_item",
  "numbered_list_item",
  "quote",
  "code",
])

// 첨부 사진의 캡션 매칭 정확도를 높이기 위해, 노션 원본 문서에서 그 사진 "바로 옆"에
// 저자가 실제로 쓴 텍스트를 앵커로 재구성한다. 저자가 사진 바로 앞뒤에 쓴 문장은
// "사시미", "계란찜", "샐러드"처럼 LLM이 재작성한 문단에서도 거의 그대로 재사용되는
// 일상 단어일 확률이 높아, 비전으로 새로 생성한 캡션 키워드만 쓸 때보다
// keywordOverlapScore 적중률이 크게 올라간다.
//
// 저자는 보통 [사진][그 사진 설명] 순으로 문서를 쓴다. 그런데 예전 구현은 "직전
// 텍스트"를 앵커로 우선 사용했다(누적 pending 배열에서 최근 텍스트를 가져오는 방식).
// 그 결과 두 번째 사진부터는 "자기 설명"이 아니라 "직전 사진의 설명"이 앵커가 되어
// 매칭 전체가 한 칸씩 밀리는 사고로 이어졌다(실측 확인: [IMG_A][TEXT_A][IMG_B][TEXT_B]
// 구조에서 IMG_B의 앵커가 TEXT_B가 아니라 TEXT_A가 됨). 이를 바로잡기 위해, 사진과
// 사진 "사이" 구간(segment)을 먼저 전부 모은 뒤, 각 사진의 앵커로 그 사진 "바로 다음"
// segment(직후 텍스트, 저자 서술 순서와 일치)를 최우선으로 쓰고, 다음 segment가
// 비어 있을 때만(예: 사진이 연달아 붙어 사이에 텍스트가 없는 경우) 그 앞 segment로
// 보조한다.
export function buildImageAnchorMap(blocks: NotionBlock[]): Map<string, string> {
  const captionByUrl = new Map<string, string>()
  const imageUrls: string[] = []
  // segments[k]는 k번째 이미지 "이전"이자 (k-1)번째 이미지 "이후"에 오는 서술 텍스트다.
  // segments[imageUrls.length]는 마지막 이미지 이후의 텍스트가 된다.
  const segments: string[] = [""]

  for (const block of blocks) {
    if (block.type === "image" && block.imageUrl) {
      captionByUrl.set(block.imageUrl, block.content ?? "")
      imageUrls.push(block.imageUrl)
      segments.push("")
    } else if (NARRATIVE_BLOCK_TYPES.has(block.type) && block.content) {
      const lastIdx = segments.length - 1
      segments[lastIdx] = segments[lastIdx] ? `${segments[lastIdx]}, ${block.content}` : block.content
    }
  }

  const map = new Map<string, string>()
  imageUrls.forEach((url, i) => {
    const ownCaption = captionByUrl.get(url) ?? ""
    const nextText = segments[i + 1] ?? ""
    const prevText = nextText ? "" : segments[i] ?? ""
    map.set(url, [ownCaption, nextText, prevText].filter(Boolean).join(", "))
  })

  return map
}

// Notion 첨부 URL은 S3 서명 쿼리스트링을 포함하므로, 드물게 같은 세션 안에서도 값이
// 달라질 가능성에 대비해 경로만으로도 2차 매칭을 시도한다(urlPath와 동일한 원리).
function urlPathOnly(url: string): string {
  try {
    const parsed = new URL(url)
    return parsed.origin + parsed.pathname
  } catch {
    return url
  }
}

function lookupAnchor(anchorMap: Map<string, string>, url: string): string {
  const direct = anchorMap.get(url)
  if (direct !== undefined) return direct

  const path = urlPathOnly(url)
  for (const [key, value] of anchorMap) {
    if (urlPathOnly(key) === path) return value
  }
  return ""
}

interface InsertImagesResult {
  text: string
  leadImageUrl?: string
}

// 사용자 첨부 사진과 부족분(실사 검색/AI 생성)을 모두 서술형 문단 사이사이에 프로그래밍적으로
// 끼워넣는다. 첨부 사진의 URL은 LLM에게 애초에 주지 않으므로(위 formatImageAttachmentHints
// 참고) 여기서 코드가 직접 삽입해야 실제로 첨부한 사진이 결과에 반드시 포함된다.
// 모든 카테고리가 동일하게 (첨부 → 웹 검색) 파이프라인을 따르고,
// allowAiFallback=true인 카테고리(결혼·육아·기타)만 AI 이미지로 보완한다.
// allowAiFallback=false인 카테고리(나들이·맛집)는 부족한 슬롯을 비워둔다.
async function insertImages(
  text: string,
  apiKey: string,
  post: Post,
  placeName?: string
): Promise<InsertImagesResult> {
  const attachments = (post.contentAttachments ?? []).filter((a) => a.kind === "image")
  const entry = post.category ? CATEGORY_STYLE_NOTES[post.category] : undefined
  const allowAiFallback = entry?.allowAiFallback ?? DEFAULT_ALLOW_AI_FALLBACK

  let paragraphs = splitLongParagraphs(text.split("\n\n"))

  const mapLink = (post.contentAttachments ?? []).find(
    (a) => a.kind === "link" && isNaverMapUrl(a.url)
  )
  const placeId = mapLink ? extractNaverPlaceId(mapLink.url) : null

  // STEP 1(최우선): 첨부 사진을 배치 비전 호출로 분석(캡션+외관 여부, 여러 장을 한 번의
  // 호출로 묶음). 사용자의 실제 사진을 다루는 이 작업이 가장 중요하므로, 무료 티어
  // 할당량이 남아있을 때 가장 먼저 소비한다 — 부족분 채우기(STEP 3, 검색·검증·AI 생성)를
  // 먼저 실행하면 할당량이 앞에서 소진돼 정작 중요한 캡션/외관 판별이 실패하는 사고가
  // 실측으로 확인됐다.
  const analyses =
    attachments.length > 0
      ? await analyzeImagesBatch(
          apiKey,
          attachments.map((a) => ({ url: a.url, existingLabel: a.label }))
        )
      : []

  // STEP 1.5: AI Requirements(post.aiInstructions)가 본문에 없는 새 이미지 추가를
  // 요청하면, 그 내용으로 삽화를 생성해 실제 첨부 사진과 동일하게 취급한다 — 뒤이은
  // 모든 배치 로직(대표/메뉴판/매장내부 판별, 내용 기반 매칭 등)을 그대로 재사용하기
  // 위함이다. attachments/analyses에 먼저 합류시키면 아래 shortfall 계산(targetCount
  // - attachments.length)이 이 사진을 자동으로 반영하므로, 이미 첨부 사진 수가
  // 카테고리 목표치를 채운 글이어도 요청한 이미지만큼 슬롯이 추가로 늘어난다 — 사용자가
  // 그 글 하나에 한해 명시적으로 요청한 것이므로 카테고리의 부족분 자동 채움 정책(allowAiFallback)과
  // 무관하게 항상 포함한다.
  // 요청 카테고리(메뉴판/외관/내부)가 이미 전용 배치 슬롯을 갖고 있으므로, 검색 결과를
  // attachments 일반 풀로 합류시키지 않고 아래 각 슬롯 해석에서 "명시적 지정값"으로
  // 최우선 사용한다. 그렇지 않으면 첨부 사진 중 하나가 이미(때로는 잘못) 같은
  // 카테고리로 분류돼 있을 때 findIndex가 그 기존 사진을 먼저 집어가버려, 사용자가
  // 새로 요청한 사진이 무시되고 뒤이은 일반 캡션 매칭 풀로 새어 들어가 엉뚱한 문단에
  // 붙는 사고가 실측 확인됐다(예: 와인 메뉴판이 이미 "메뉴판"으로 분류돼 있어, 사용자가
  // 웹 검색으로 새로 찾아온 음식 메뉴판 사진이 "매장 내부" 문단 옆에 엉뚱하게 붙음).
  let requestedMenuUrl: string | undefined
  let requestedExteriorUrl: string | undefined
  let requestedInteriorUrl: string | undefined

  if (post.aiInstructions) {
    const requested = await extractRequestedImageBrief(apiKey, post.aiInstructions)
    if (requested) {
      // "웹 검색"/"실제 사진"처럼 실사를 명시적으로 요청하고, 이미 검증된 검색
      // 함수가 있는 카테고리(메뉴판/외관/내부)면 AI 생성 대신 그 함수를 그대로
      // 재사용한다 — STEP 2에서 쓰는 것과 동일한 신뢰 경계(placeId 기반 검증)를 쓴다.
      let requestedUrl: string | null = null
      let matchedCategory: "menu" | "exterior" | "interior" | null = null
      if (requested.mode === "search") {
        if (requested.category === "menu") {
          requestedUrl = await findMenuImageViaSearch(apiKey, placeName ?? post.title, placeId)
          if (requestedUrl) matchedCategory = "menu"
        } else if (requested.category === "exterior") {
          requestedUrl = await findExteriorImageViaSearch(apiKey, placeName ?? post.title, placeId)
          if (requestedUrl) matchedCategory = "exterior"
        } else if (requested.category === "interior") {
          requestedUrl = await findInteriorImageViaSearch(apiKey, placeName ?? post.title, placeId)
          if (requestedUrl) matchedCategory = "interior"
        }
      }

      // 검색으로 못 찾았거나(카테고리 미지원/검증 실패) 애초에 AI 생성을 원한 요청이면
      // 기존처럼 AI 생성으로 폴백한다 — 빈손으로 끝나지 않도록 하는 안전망.
      if (!requestedUrl) {
        // 부족분 자동 채움(기본 2회)과 달리, 초안 1건당 최대 1장만 생성되는 명시적
        // 요청 이미지는 시도 횟수를 늘려도 API 부담이 크지 않으므로 4회까지 시도한다.
        requestedUrl = await generateVerifiedAiImage(apiKey, requested.brief, "summary", true, 4)
      }

      if (requestedUrl) {
        if (matchedCategory === "menu") requestedMenuUrl = requestedUrl
        else if (matchedCategory === "exterior") requestedExteriorUrl = requestedUrl
        else if (matchedCategory === "interior") requestedInteriorUrl = requestedUrl
        else {
          // 전용 슬롯이 없는 요청(생성 모드 또는 카테고리 불명)만 기존처럼 일반
          // 첨부/분석 풀에 합류시켜 부족분 채움과 동일하게 취급한다(카드뉴스형 장식 이미지).
          attachments.push({ kind: "image", url: requestedUrl, label: requested.brief })
          analyses.push({
            caption: requested.brief,
            isExterior: false,
            isMenu: false,
            isInterior: false,
            courseStage: COURSE_STAGE_UNKNOWN,
          })
        }
      }
    }
  }

  // 같은 첨부 사진이 비전 분류에서 두 역할(예: 메뉴판+매장내부)로 동시에 태깅되는
  // 경우가 실측 확인됐다. 역할 하나를 이미 차지한 사진은 다른 역할의 findIndex에서
  // 제외해야, 그 사진이 대표/메뉴판/매장내부 슬롯 중 두 곳에 중복 삽입되지 않는다.
  const usedAttachmentIndexes = new Set<number>()

  const leadFromAttachmentIndex = analyses.findIndex((a) => a.isExterior)
  const leadFromAttachment =
    leadFromAttachmentIndex >= 0 ? attachments[leadFromAttachmentIndex] : undefined
  if (leadFromAttachmentIndex >= 0) usedAttachmentIndexes.add(leadFromAttachmentIndex)

  let leadImageUrl: string | undefined = requestedExteriorUrl ?? leadFromAttachment?.url
  let leadFromSearch = false

  // STEP 2: 첨부 사진이 하나 이상 있는데 그중 외관 사진이 없고, 방문 후기형 카테고리
  // (나들이/맛집)면 웹에서 외관 사진을 찾는다. 첨부 사진이 아예 없는 글(사진 없이
  // 텍스트만 있는 경우)은 애초에 "대표 사진"이라는 개념이 약하므로 검색을 시도하지
  // 않는다. 검색으로 찾은 사진은 원래 attachments 목록에 없으므로, 여기서 직접
  // 삽입해야 실제로 본문에 반영된다. 부족분(shortfall) 슬롯 하나를 대체한 것으로
  // 취급해 전체 이미지 개수가 카테고리 목표치와 계속 일치하게 한다.
  //
  // findExteriorImageViaSearch에 placeId를 넘기면, 글 제목/상호명 텍스트로 웹 전체를
  // 검색하는 대신 사용자가 Notion 속성(지도 URL)으로 등록한 그 place ID의 실제
  // 등록 사진(업체가 직접 올린 사진 등)만 후보로 검증한다 — 이미 "이 가게가 맞다"는
  // 게 지도 URL로 검증돼 있어, 동명의 다른 가게나 무관한 사진이 섞이는 사고를
  // 막는다(실측 확인: 이름 기반 웹 검색은 낯선 타인의 사진을 가져오는 사고가 있었다).
  if (!leadImageUrl && !allowAiFallback && attachments.length > 0) {
    const searched = await findExteriorImageViaSearch(apiKey, placeName ?? post.title, placeId)
    if (searched) {
      leadImageUrl = searched
      leadFromSearch = true
    }
  }

  // 대표(외관) 사진은 이미지 후보 계산보다 먼저, 인사말 바로 다음(매장정보 인용구·모든
  // 소제목보다 앞, 사용자 요청에 따른 순서)에 독립된 문단으로 끼워넣는다. 뒤이어 계산하는
  // candidates는 이 삽입이 반영된 배열 기준이라, 이 문단은 마커만 있는 문단이라 후보에서
  // 자동 제외되고(getVisualParagraphCandidates의 마커 검사) 이후 인덱스도 이 삽입 이후
  // 값으로 일관된다. insertAt은 리드 사진 삽입 여부와 무관하게 "인사말이 끝나는 지점"을
  // 가리키므로, 아래 메뉴판 배치 폴백에서도 재사용한다(대표사진과 같은 사고 — 소제목을
  // 못 찾은 폴백이 문서에서 가장 이른 후보를 집어 아직 인사말이 안 끝난 자리에 붙는 것을
  // 막기 위함).
  const insertAt = findLeadInsertionIndex(paragraphs)
  const contentStartIndex = leadImageUrl ? insertAt + 1 : insertAt
  if (leadImageUrl) {
    paragraphs = [
      ...paragraphs.slice(0, insertAt),
      `[사진 원본 - 위치 유지, 절대 수정/삭제/설명 창작 금지: ${leadImageUrl}]`,
      ...paragraphs.slice(insertAt),
    ]
  }

  const candidates = getVisualParagraphCandidates(paragraphs)
  if (candidates.length === 0)
    return { text: splitClosingSummary(paragraphs.join("\n\n")), leadImageUrl }

  // 이미지 목표 개수를 "카테고리 최소값" 또는 "글 길이 기반값" 중 더 큰 값으로 결정
  const minImageCount = entry?.aiImageCount ?? DEFAULT_AI_IMAGE_COUNT
  const imagesPerParagraphs = entry?.imagesPerParagraphs ?? 5
  const lengthBasedCount = Math.ceil(candidates.length / imagesPerParagraphs)
  const targetCount = Math.max(minImageCount, lengthBasedCount)

  const shortfall = Math.max(targetCount - attachments.length, 0)
  const totalSlots = attachments.length + shortfall
  if (totalSlots === 0)
    return { text: splitClosingSummary(paragraphs.join("\n\n")), leadImageUrl }

  const picker = createLeastUsedPicker(candidates)

  const result = [...paragraphs]
  // 배열에 새 원소를 끼워넣는 대신 대상 문단 뒤/앞에 마커를 붙이므로 인덱스가 밀리지 않는다.
  // 같은 문단에 마커가 여러 개 붙는 것도 안전하게 처리된다(비슷한 사진끼리 묶이는 효과).
  const buildImageMarker = (imageUrl: string) =>
    `[사진 원본 - 위치 유지, 절대 수정/삭제/설명 창작 금지: ${imageUrl}]`
  const appendImageMarker = (paragraphIndex: number, imageUrl: string) => {
    result[paragraphIndex] = result[paragraphIndex] + `\n\n${buildImageMarker(imageUrl)}`
  }
  // 글의 기본 구조를 "사진 → 설명"으로 해달라는 요청에 따라, 소제목이 아닌 실제 서술
  // 문단에는 사진 마커를 텍스트 뒤가 아니라 앞에 붙인다. 다만 즉시 prepend하면 같은
  // 문단에 사진이 여러 장 붙을 때(그룹 배치) 나중에 붙인 사진이 먼저 붙은 사진보다
  // 위로 올라가 순서가 뒤집히므로, 큐에 순서대로 모아뒀다가 모든 배치가 끝난 뒤
  // 한 번에 문단 앞에 합친다(아래 최종 반환 직전 flush 참고).
  const pendingLeadingMarkers = new Map<number, string[]>()
  const prependImageMarker = (paragraphIndex: number, imageUrl: string) => {
    const queue = pendingLeadingMarkers.get(paragraphIndex) ?? []
    queue.push(buildImageMarker(imageUrl))
    pendingLeadingMarkers.set(paragraphIndex, queue)
  }

  // 메뉴판 사진도 대표(외관) 사진과 동일한 원칙으로 반드시 포함시킨다(사용자 요청) —
  // 첨부 중 메뉴판으로 판별된 사진이 있으면 그걸 쓰고, 없으면 findMenuImageViaSearch로
  // 찾는다(placeId가 있으면 검증된 매장 사진 우선, 없으면 텍스트 검색 폴백 — 외관과
  // 동일한 신뢰도 원칙). "메뉴판 ▼" 소제목 문단을 찾을 수 있으면 그 바로 다음 후보
  // 문단에 강제 배치해 소제목과 사진이 자연스럽게 붙도록 한다.
  const menuFromAttachmentIndex = analyses.findIndex(
    (a, i) => a.isMenu && !usedAttachmentIndexes.has(i)
  )
  const menuFromAttachment =
    menuFromAttachmentIndex >= 0 ? attachments[menuFromAttachmentIndex] : undefined
  if (menuFromAttachmentIndex >= 0) usedAttachmentIndexes.add(menuFromAttachmentIndex)
  let menuImageUrl: string | undefined = requestedMenuUrl ?? menuFromAttachment?.url
  let menuFromSearch = false

  if (!menuImageUrl && !allowAiFallback && attachments.length > 0) {
    const searched = await findMenuImageViaSearch(apiKey, placeName ?? post.title, placeId)
    if (searched) {
      menuImageUrl = searched
      menuFromSearch = true
    }
  }

  let menuParagraphIndex: number | undefined
  if (menuImageUrl) {
    // "메뉴판 ▼" 소제목을 못 찾으면(실측 확인: LLM이 "음식 사진 ▼" 등 다른 표현을 써서
    // MENU_HEADING_PATTERN이 매치되지 않는 경우가 있다) picker.pick()으로 바로
    // 넘어갔는데, candidates[0]이 사실상 아직 인사말이 안 끝난 자리(예: 인사말 훅
    // 문장 중 하나)라 메뉴판 사진이 글 맨 위에 붙어버리는 사고가 실측 확인됐다.
    // 대표 사진과 같은 기준(contentStartIndex, "인사말+매장정보가 끝나는 지점")보다
    // 뒤에 있는 후보를 우선 찾고, 그마저 없을 때만 picker.pick()으로 폴백한다.
    //
    // "메뉴판 ▼" 바로 다음에 다른 소제목("매장 내부 ▼" 등)이 곧장 이어지면
    // findCandidateAfterHeading이 안전하게 undefined를 반환하는데(다른 소제목 구간
    // 침범 방지), 그다음 폴백이 "문서 전체에서 그냥 가장 이른 후보"를 집어버려서
    // 메뉴판과 전혀 무관한 문단(예: 샐러드/계란찜 소개 문단)에 메뉴판 사진이 붙는
    // 사고가 실측 확인됐다. 소제목 자체는 찾았으니, 이 경우엔 대표 사진처럼 소제목
    // 문단 자신에 직접 붙여 적어도 "메뉴판 ▼" 바로 아래에 위치하도록 한다.
    const menuHeadingIndex = paragraphs.findIndex((p) => MENU_HEADING_PATTERN.test(p.trim()))
    menuParagraphIndex =
      findCandidateAfterHeading(paragraphs, candidates, MENU_HEADING_PATTERN) ??
      (menuHeadingIndex !== -1 ? menuHeadingIndex : undefined) ??
      candidates.find((c) => c >= contentStartIndex) ??
      picker.pick()
    // 대체 후보가 없어 소제목 문단 자체로 폴백한 경우는 사진이 소제목보다 위로 올라가면
    // 어색하므로 그대로 뒤에 붙이고, 실제 서술 문단이면 "사진 → 설명" 순서(사용자 요청)로 앞에 붙인다.
    if (menuParagraphIndex === menuHeadingIndex) {
      appendImageMarker(menuParagraphIndex, menuImageUrl)
    } else {
      prependImageMarker(menuParagraphIndex, menuImageUrl)
    }
    picker.markUsed(menuParagraphIndex)
  }

  // "매장 내부 ▼" 소제목이 생성되는데도 관련 사진이 하나도 안 붙는 사고를 막기 위해,
  // 메뉴판과 동일한 원칙(반드시 포함)으로 매장 내부 사진을 찾아 배치한다. 첨부 중 내부로
  // 판별된 사진이 있으면 그걸 쓰고, 없으면 findInteriorImageViaSearch로 찾는다(place
  // 등록 사진이 없으면 웹 검색으로도 채운다 — 매장 내부는 외관과 달리 place에 등록된
  // 사진 자체가 부족한 경우가 흔해, 빈 자리로 남기지 않는 것을 우선한다).
  const interiorFromAttachmentIndex = analyses.findIndex(
    (a, i) => a.isInterior && !usedAttachmentIndexes.has(i)
  )
  const interiorFromAttachment =
    interiorFromAttachmentIndex >= 0 ? attachments[interiorFromAttachmentIndex] : undefined
  if (interiorFromAttachmentIndex >= 0) usedAttachmentIndexes.add(interiorFromAttachmentIndex)
  let interiorImageUrl: string | undefined = requestedInteriorUrl ?? interiorFromAttachment?.url
  let interiorFromSearch = false

  if (!interiorImageUrl && !allowAiFallback && attachments.length > 0) {
    const searched = await findInteriorImageViaSearch(apiKey, placeName ?? post.title, placeId)
    // 외관 사진과 같은 사진이 검색으로 다시 뽑히는 경우(같은 검색 소스에서 대표 사진과
    // 겹칠 수 있음)를 배제해, 두 소제목 자리에 같은 사진이 중복 배치되는 것을 막는다.
    if (searched && searched !== leadImageUrl) {
      interiorImageUrl = searched
      interiorFromSearch = true
    }
  }

  let interiorParagraphIndex: number | undefined
  if (interiorImageUrl) {
    const headingIndex = paragraphs.findIndex((p) => INTERIOR_HEADING_PATTERN.test(p.trim()))
    interiorParagraphIndex =
      headingIndex !== -1
        ? headingIndex
        : candidates.find((c) => c >= contentStartIndex && c !== menuParagraphIndex) ??
          picker.pick()
    if (interiorParagraphIndex === headingIndex) {
      appendImageMarker(interiorParagraphIndex, interiorImageUrl)
    } else {
      prependImageMarker(interiorParagraphIndex, interiorImageUrl)
    }
    picker.markUsed(interiorParagraphIndex)
  }

  // 나머지 첨부 사진(리드/메뉴판/매장내부로 뽑히지 않은 것)은 위치 순서가 아니라 캡션 키워드
  // 겹침으로 배치한다 — 균등 간격 배치는 "우니초밥을 얘기하는 문단에 엉뚱한 사진이
  // 붙는" 사고의 원인이었다. 메뉴판 사진이 이미 문단을 썼으므로, 후보 목록에서도 그
  // 문단을 미리 제외한다(리드 사진은 별도 문단으로 삽입되어 애초에 candidates에 없다).
  //
  // "순서 상관없이 내용이 맞는 문단에 매칭해달라"는 요청에 따라, 사진을 그룹으로 묶어
  // 배치하던 방식(비슷한 사진 전원이 한 문단에 몰림 — 실측 확인: 초밥 사진 8장이 한
  // 문단에 쌓인 사고)을 폐지하고 사진 개별 단위로 내용 매칭만 수행한다(아래
  // nonDessertEntries 처리 참고). 매칭이 실패해도(캡션 없음, 겹치는 키워드 없음 등)
  // 첨부 사진은 반드시 결과에 포함해야 하므로(전부 포함 불변식), 아직 사진이 없는
  // 후보 문단을 우선 고르는 picker를 최종 폴백으로 쓴다.
  // 노션 원본 문서에서 각 첨부 사진 바로 다음에 저자가 실제로 쓴 텍스트를 앵커로
  // 재구성한다(위 buildImageAnchorMap 설명 참고). 매칭용 캡션에만 결합해 적중률을 높인다.
  const anchorMap = buildImageAnchorMap(post.blocks ?? [])

  const matchableEntries = attachments
    .map((attachment, i) => ({
      attachment,
      analysis: analyses[i],
      anchor: lookupAnchor(anchorMap, attachment.url),
    }))
    .filter(
      // 슬롯에 실제로 쓰인 최종 URL(leadImageUrl 등) 기준으로 제외해야 한다 — aiInstructions의
      // 명시적 검색 요청이 기존 첨부 사진의 역할을 대체한 경우(requestedMenuUrl 등),
      // 대체된 옛 첨부 사진은 더 이상 그 슬롯에 쓰이지 않으므로 "전부 포함 불변식"에 따라
      // 일반 매칭 풀로 남아 다른 문단에 배치돼야 한다(조용히 누락되면 안 됨).
      ({ attachment }) =>
        attachment.url !== leadImageUrl &&
        attachment.url !== menuImageUrl &&
        attachment.url !== interiorImageUrl
    )

  // 디저트로 판별된 사진은 일반 그룹 매칭에서 미리 빼내, 후보 문단 중 뒤쪽(마무리 직전)
  // 구간에서만 고르도록 별도 처리한다(위 DESSERT_CAPTION_PATTERN 설명 참고). courseStage가
  // 이미 비전 단계에서 디저트로 강제 동기화되어 있으므로(imageMatching.ts의 analyzeImagesBatch
  // 참고) courseStage 검사만으로 충분하지만, 안전망으로 캡션 패턴도 함께 확인한다.
  const isDessertEntry = ({ analysis }: (typeof matchableEntries)[number]) =>
    analysis.courseStage === COURSE_STAGE_DESSERT || DESSERT_CAPTION_PATTERN.test(analysis.caption)
  const dessertEntries = matchableEntries.filter(isDessertEntry)
  const nonDessertEntries = matchableEntries.filter((entry) => !isDessertEntry(entry))

  const reservedByLeadSlots = new Set(
    [menuParagraphIndex, interiorParagraphIndex].filter((v): v is number => v !== undefined)
  )

  // 디저트가 차지한 가장 이른 후보 문단. 비-디저트 사진은 이 지점 이전으로만 배치를
  // 제한해, "아이스크림 뒤에 다른 음식 사진이 옴" 사고를 구조적으로 차단한다(느슨한
  // "뒤쪽 20% 안에서 고른다"는 예전 방식은 그 구간 안에서도 비-디저트가 디저트보다
  // 뒤에 배치될 수 있어 재발했다).
  let earliestDessertCandidateIndex: number | undefined

  if (dessertEntries.length > 0) {
    const basePool = candidates.filter((index) => !reservedByLeadSlots.has(index))
    // 디저트는 반드시 "진짜 마지막 후보 문단"부터 뒤에서 채운다. 예전에는 "뒤쪽 20%
    // 풀 중 최소 사용" 방식(createLeastUsedPicker)이라 사진이 1장뿐이면 그 풀의 맨
    // 앞(=진짜 마지막 문단보다 앞)에 배치됐는데, 비-디저트 사진은 이 지점 이전으로만
    // 제한되므로 디저트와 진짜 마지막 문단 사이에 아무도 못 쓰는 빈 구간이 남아
    // 통째로 사진 없이 텍스트만 이어지는 사고로 이어졌다(사용자 신고: "후반부 글
    // 밀도가 너무 높다"). 뒤에서부터 순서대로 채우면 이 빈 구간이 생기지 않는다.
    dessertEntries.forEach(({ attachment }, i) => {
      const paragraphIndex = basePool[basePool.length - 1 - i] ?? basePool[basePool.length - 1]
      if (paragraphIndex === undefined) return
      prependImageMarker(paragraphIndex, attachment.url)
      picker.markUsed(paragraphIndex)
      // 이후 nonDessert 배치가 이 문단을 다시 쓰지 않도록 예약 목록에 합류시킨다.
      reservedByLeadSlots.add(paragraphIndex)
      earliestDessertCandidateIndex =
        earliestDessertCandidateIndex === undefined
          ? paragraphIndex
          : Math.min(earliestDessertCandidateIndex, paragraphIndex)
    })
  }

  // 한 문단에 사진이 몰릴 수 있는 최대 장수. "순서 상관없이 내용 맞는 문단에 매칭해달라"는
  // 요청에 따라 그룹 단위 배치(비슷한 사진 전원을 한 문단에 배정)를 폐지했지만, 완전히
  // 무제한으로 풀면 캡션이 서로 비슷한 사진끼리(예: 초밥 여러 장) 여전히 한 문단에 쏠릴 수
  // 있어(실측 확인: 초밥 사진 8장이 한 문단에 쌓인 사고) 상한을 둔다.
  const MAX_IMAGES_PER_PARAGRAPH = 2

  if (nonDessertEntries.length > 0) {
    const basePool = candidates.filter(
      (index) =>
        !reservedByLeadSlots.has(index) &&
        (earliestDessertCandidateIndex === undefined || index < earliestDessertCandidateIndex)
    )
    const middleCandidates = trimHeadAndTail(basePool)
    // 매칭 단계는 trimHeadAndTail이 아니라 basePool(전체 후보)을 써야 한다 —
    // trimHeadAndTail은 "빈 문단에 사진을 억지로 끼워넣지 않기 위한 간격 채우기용" 중반부
    // 제한인데, 잡담(ATMOSPHERE_COMMENT_PATTERN)이 이미 candidates에서 걸러진 뒤라 남은
    // 후보의 맨 앞은 대개 이미 코스의 첫 음식(전채) 문단이다. 여기에 trimHeadAndTail의
    // 퍼센트 트리밍을 또 적용하면 그 문단이 매칭 후보에서 통째로 빠져, 실제로는 캡션과
    // 정확히 겹치는 사진(예: "계란찜"/"샐러드")이 매칭 대상에서 사라지고 한두 문단 뒤로
    // 밀려 붙는 사고로 이어진다(실측 확인). 간격 채우기(middlePicker)와 밀도 재분배
    // (redistributeForDensity)는 이 "중반부만" 제한을 그대로 유지한다 — 그쪽은 애초에
    // 매칭이 실패한 사진을 고르게 흩뿌리는 용도라 도입부/마무리를 피하는 게 여전히 맞다.
    const candidateParagraphs = basePool.map((index) => ({ index, text: paragraphs[index] }))

    // "순서 상관없이 내용이 맞는 문단에 매칭해달라"는 요청에 따라, 그룹/코스순서 기반
    // 배치를 폐지하고 사진 개별 단위로 내용(비전 캡션 + 저자 원문 앵커) 매칭만 수행한다.
    // 매칭 점수 계산에만 앵커(저자가 사진 바로 다음에 실제로 쓴 텍스트)를 비전 캡션에
    // 덧붙인다 — LLM이 재작성한 문단은 저자의 원본 단어(예: "사시미", "계란찜")를 그대로
    // 재사용할 확률이 높아, 새로 생성한 비전 캡션 키워드만 쓸 때보다 적중률이 크게 오른다.
    const nonDessertImages = nonDessertEntries.map(({ analysis, anchor }) => ({
      caption: [analysis.caption, anchor].filter(Boolean).join(", "),
      courseStage: analysis.courseStage,
    }))

    // 문단별 배정 수를 하나의 카운터로 통합 관리해, 어느 단계(LLM/키워드 폴백/형제 합류)
    // 에서 배정하든 MAX_IMAGES_PER_PARAGRAPH를 절대 넘지 않게 한다.
    const countAt = new Map<number, number>()
    const hasRoom = (paragraphIndex: number) => (countAt.get(paragraphIndex) ?? 0) < MAX_IMAGES_PER_PARAGRAPH
    const matchedIndexes: (number | null)[] = nonDessertEntries.map(() => null)
    const assign = (memberIndex: number, paragraphIndex: number) => {
      matchedIndexes[memberIndex] = paragraphIndex
      countAt.set(paragraphIndex, (countAt.get(paragraphIndex) ?? 0) + 1)
    }

    // 1차: 본문을 생성한 LLM에게 문단 목록 + 사진 캡션을 함께 보여주고 의미 기반 매칭을
    // 요청한다(실측 확인된 사고: 순수 키워드 겹침만으로는 "샐러드"/"계란찜" 같은 캡션이
    // 표현 차이로 본문과 안 겹쳐 위치 폴백으로 흩어짐). 순서는 더 이상 검증하지 않는다
    // (사용자 요청: 순서 무관 내용 매칭) — 배정된 항목은 그대로 신뢰하되, 한 문단에
    // MAX_IMAGES_PER_PARAGRAPH를 넘겨 배정된 초과분만 무효화해 아래 폴백에 넘긴다.
    try {
      const llmResult = await matchImagesToParagraphsViaLlm(
        apiKey,
        nonDessertImages,
        candidateParagraphs,
        post.aiInstructions
      )
      llmResult?.forEach((paragraphIndex, memberIndex) => {
        if (paragraphIndex !== null && hasRoom(paragraphIndex)) assign(memberIndex, paragraphIndex)
      })
    } catch (error) {
      console.warn("[llm] 이미지-문단 LLM 매칭 실패 - 결정론적 폴백 사용", error)
    }

    // 2차(폴백): LLM이 배정하지 못한(또는 상한 초과로 무효화된) 사진만, 순서 제약 없는
    // 키워드 겹침 매칭(matchImagesToParagraphs)으로 채운다. LLM이 아예 실패한 경우(가장
    // 흔한 경로 — 모델 미지원/할당량 등)에는 비슷한 사진 여러 장이 온전히 상한(2장)까지
    // 같은 문단에 묶여야 하므로, 이 호출 자체에는 상한을 그대로 넘겨 전달한다 — 다만
    // 이 함수는 자체 카운터로 계산하므로, 실제 반영은 위 통합 countAt/hasRoom으로 다시
    // 한번 검증해 LLM이 이미 채워둔 여유까지 함께 지킨다.
    {
      const unmatchedMemberIndexes = matchedIndexes
        .map((v, i) => (v === null ? i : -1))
        .filter((i) => i !== -1)
      if (unmatchedMemberIndexes.length > 0) {
        const fallbackResult = matchImagesToParagraphs(
          unmatchedMemberIndexes.map((i) => nonDessertImages[i]),
          candidateParagraphs,
          MAX_IMAGES_PER_PARAGRAPH
        )
        fallbackResult.forEach((paragraphIndex, k) => {
          if (paragraphIndex !== null && hasRoom(paragraphIndex)) assign(unmatchedMemberIndexes[k], paragraphIndex)
        })
      }
    }

    // 2.5차(형제 합류): 그래도 남은 사진은, 이미 배정된 사진 중 캡션 키워드가 겹치는
    // (=같은 종류의 사진) "형제"가 있으면 그 문단에 합류시킨다(상한 내에서만). 이 단계
    // 없이 곧바로 3차 위치 기반 폴백에 넘기면, 캡션이 전혀 안 겹치는 잡담 문단(예: "매장
    // 내부")에 떨어질 위험이 있다(실측 확인: 카테고리 상한을 넘긴 초밥 사진이 무관한
    // 문단에 배치된 사고). 그룹 전체를 무제한으로 몰아넣던 예전 방식과 달리 이번엔
    // hasRoom으로 상한을 지키므로, 사진 여러 장이 한 문단에 무한정 쌓이는 사고는
    // 재발하지 않는다.
    matchedIndexes.forEach((paragraphIndex, memberIndex) => {
      if (paragraphIndex !== null) return
      const myCaption = nonDessertImages[memberIndex].caption
      const siblingParagraph = matchedIndexes.find(
        (v, i) =>
          v !== null &&
          i !== memberIndex &&
          hasRoom(v) &&
          captionsShareKeyword(myCaption, nonDessertImages[i].caption)
      )
      if (siblingParagraph !== undefined && siblingParagraph !== null) assign(memberIndex, siblingParagraph)
    })

    // 3차(최종 폴백): 그래도 배정 못 한(캡션/앵커가 전혀 안 겹친) 사진은 위치 기반으로
    // 아직 비어있는 문단에 고르게 흩뿌린다. 이 픽만 redistributeForDensity의 재배치
    // 대상이 된다 — 내용 매칭(1~2.5차)으로 확정된 사진은 공백 메우기 때문에 다시
    // 옮겨지지 않는다(아래 contentMatchedMemberIndexes 참고, "정확히 매칭된 사진이
    // 재배치로 다시 틀어지는" 역효과를 막기 위함).
    const middlePicker = createSpacedGapPicker(middleCandidates.length > 0 ? middleCandidates : candidates)
    matchedIndexes.forEach((paragraphIndex) => {
      if (paragraphIndex !== null) middlePicker.markUsed(paragraphIndex)
    })

    const contentMatchedMemberIndexes = new Set<number>()
    const memberParagraphIndex = new Array<number>(nonDessertEntries.length)
    matchedIndexes.forEach((paragraphIndex, memberIndex) => {
      if (paragraphIndex !== null) {
        memberParagraphIndex[memberIndex] = paragraphIndex
        contentMatchedMemberIndexes.add(memberIndex)
      } else {
        const picked = middlePicker.pick()
        memberParagraphIndex[memberIndex] = picked
        middlePicker.markUsed(picked)
      }
    })

    const MAX_CONSECUTIVE_GAP = 2
    const balancedParagraphIndex = redistributeForDensity(
      memberParagraphIndex,
      middleCandidates.length > 0 ? middleCandidates : candidates,
      MAX_CONSECUTIVE_GAP,
      contentMatchedMemberIndexes
    )

    balancedParagraphIndex.forEach((paragraphIndex, memberIndex) => {
      picker.markUsed(paragraphIndex)
      // "사진 → 설명" 구조(사용자 요청)로, 사진 마커를 문단 텍스트 뒤가 아니라 앞에 붙인다.
      prependImageMarker(paragraphIndex, nonDessertEntries[memberIndex].attachment.url)
    })
  }

  // STEP 3: 부족분(검색/AI 생성)으로 채운다 — 아직 사진이 없는 후보 문단을 우선으로 고른다.
  // 리드/메뉴판/매장내부 사진을 검색으로 찾았다면(leadFromSearch/menuFromSearch/
  // interiorFromSearch) 그만큼 부족분 슬롯을 줄인다(이미 그 자리들을 채웠으므로 전체
  // 이미지 개수가 카테고리 목표치와 계속 일치하게 한다).
  const effectiveShortfall = Math.max(
    shortfall - (leadFromSearch ? 1 : 0) - (menuFromSearch ? 1 : 0) - (interiorFromSearch ? 1 : 0),
    0
  )
  const shortfallPoints: number[] = []
  for (let i = 0; i < effectiveShortfall; i++) {
    const pick = picker.pick()
    shortfallPoints.push(pick)
    picker.markUsed(pick)
  }
  const shortfallImages =
    shortfallPoints.length > 0
      ? await resolveShortfallImages(
          shortfallPoints,
          paragraphs,
          post.title,
          post.tags,
          apiKey,
          allowAiFallback,
          placeId
        )
      : []

  shortfallPoints.forEach((pointIndex, k) => {
    const imageUrl = shortfallImages[k]
    if (!imageUrl) return
    // 검색/생성으로 채운 부족분도 동일하게 "사진 → 설명" 순서로 붙인다.
    prependImageMarker(pointIndex, imageUrl)
  })

  // 큐에 모아둔 "사진 → 설명" 순서 마커를 문단 앞에 최종 반영한다(위 prependImageMarker 설명 참고).
  pendingLeadingMarkers.forEach((markers, paragraphIndex) => {
    result[paragraphIndex] = `${markers.join("\n\n")}\n\n${result[paragraphIndex]}`
  })

  return { text: splitClosingSummary(result.join("\n\n")), leadImageUrl }
}

export interface NaverDraftResult {
  content: string
  // 초안 본문 최상단에 배치된 대표(외관) 사진 URL. 호출부(route.ts)가 이 값으로 DB의
  // Post.imageUrl(카드 썸네일)을 함께 동기화할 수 있도록 반환한다.
  leadImageUrl?: string
}

/**
 * LLM(Gemini)을 이용한 네이버 블로그 스타일 초안 생성
 */
export async function generateNaverDraft(
  post: Post,
  styleGuide?: string
): Promise<NaverDraftResult> {
  const apiKey = process.env.LLM_API_KEY
  if (!apiKey) {
    throw new Error("LLM_API_KEY가 설정되지 않았습니다.")
  }

  const verifiedPlaceInfo = await buildVerifiedPlaceInfoText(apiKey, post.contentAttachments ?? [])

  const ai = new GoogleGenAI({ apiKey })
  const contents = buildUserMessage(post, verifiedPlaceInfo.text)
  const config = {
    systemInstruction: buildSystemPrompt(styleGuide, post.category),
    httpOptions: { timeout: TIMEOUT_MS },
    tools: [{ urlContext: {} }],
  }

  let lastError: unknown
  for (const model of MODEL_FALLBACK_CHAIN) {
    try {
      const response = await withRetry(() =>
        ai.models.generateContent({ model, contents, config })
      )

      if (!response.text) {
        throw new Error("LLM 응답에서 텍스트를 추출할 수 없습니다.")
      }

      const { text, leadImageUrl } = await insertImages(
        response.text,
        apiKey,
        post,
        verifiedPlaceInfo.placeName
      )
      return { content: text, leadImageUrl }
    } catch (error) {
      if (!shouldTryNextModel(error)) throw error
      console.warn(`[llm] ${model} 사용 불가(할당량 소진/미지원) — 다음 모델로 전환`, error)
      lastError = error
    }
  }

  const groqText = await generateGroqText(config.systemInstruction, contents)
  if (groqText) {
    console.warn("[llm] Gemini 전체 모델 소진 — Groq 텍스트 생성으로 폴백")
    const { text, leadImageUrl } = await insertImages(
      groqText,
      apiKey,
      post,
      verifiedPlaceInfo.placeName
    )
    return { content: text, leadImageUrl }
  }

  throw lastError
}
