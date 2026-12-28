export type AboutHighlight = { label: string; value: string; desc: string };
export type AboutStrength = { key: string; title: string; desc: string; link?: string };
export type AboutTalk = {
  date: string;
  title: string;
  venue: string;
  detail?: string;
  link?: string;
  image?: string;
  isBook?: boolean;
};
export type AboutSkillRow = { cat: string; items: string[] };

export const ABOUT = {
  name: "박슬기",
  role: "DATA ENGINEER · APPLIED AI",
  email: "qud9787@gmail.com",
  github: "https://github.com/parkseulkee",
  githubLabel: "github.com/parkseulkee",
  linkedin: "https://www.linkedin.com/in/seulkeepark1709/",
  linkedinLabel: "linkedin/seulkeepark1709",
  intro:
    "“지난주보다 광고 클릭이 왜 줄었을까?” 네이버에서 이 질문에 답하는 AI 에이전트 ‘애즈 어시스턴트’의 초기 설계부터 개발, 배포까지 맡았습니다. 쇼핑과 플레이스에서는 판매·유입 통계 파이프라인을 설계하고 운영했습니다.",
  highlights: [
    { label: "저서", value: "1권", desc: "LLMOps 기술서 출간" },
    { label: "발표", value: "6회+", desc: "사내외 기술 발표" },
    { label: "기고", value: "3편", desc: "NAVER D2 기술 글" },
  ] as AboutHighlight[],
  strengths: [
    {
      key: "AI Agent",
      title: "광고 성과를 설명하는 에이전트",
      link: "/projects/ads-assistant/",
      desc: "애즈 어시스턴트가 광고 성과와 설정 변경 이력을 함께 분석하도록 설계했습니다. 예를 들어 클릭이 줄기 시작한 날과 입찰가를 바꾼 날을 비교해 광고주에게 가능한 원인과 개선 방법을 제안합니다.",
    },
    {
      key: "LLMOps",
      title: "AI 리포트 설계와 품질 평가",
      link: "/projects/ai-insight-report/",
      desc: "사업자용 AI 리포트의 기획부터 베타 배포까지 이끌었습니다. 토큰 사용량을 예측할 수 있도록 분석 순서를 고정하고, 모델과 프롬프트 조합별로 답변 품질을 비교하는 도구를 만들었습니다.",
    },
    {
      key: "AI Tools",
      title: "사내 데이터 분석 에이전트",
      link: "/projects/data-analysis-agent/",
      desc: "자연어 질문을 Python 코드로 바꿔 실행하는 에이전트를 만들었습니다. 기획자와 CS 담당자가 직접 데이터를 분석할 수 있게 됐고, 사내 영역 코드 약 56만 건을 새 체계로 전환할 때도 매핑과 검증에 활용했습니다.",
    },
    {
      key: "Data Eng",
      title: "BizAdvisor 통계 파이프라인",
      link: "/projects/bizadvisor/",
      desc: "데이터 수집부터 통계 조회 API까지 개발했습니다. 채널별 구매 기여도 계산을 여러 Spark 실행기에 분산해 드라이버 메모리 할당량을 75% 줄였습니다(8GB → 2GB).",
    },
    {
      key: "Data Quality",
      title: "데이터 품질 검증 자동화",
      link: "/projects/data-quality/",
      desc: "원천 데이터부터 서비스 통계와 사내 데이터 마트까지 총 21종에 자동 검증을 도입했습니다. 이상이 감지되면 팀에 알리고 DataHub에서 문제가 생긴 컬럼의 출처를 추적할 수 있게 했습니다.",
    },
    {
      key: "공유",
      title: "기술 발표와 저술",
      link: "/work/llmops-activity/",
      desc: "프롬프트 평가 도구를 만들며 배운 점을 NAVER D2에 기고하고, 『LLMOps를 활용한 LLM 엔지니어링』에 담았습니다. 네이버 Tech Meetup에서는 에이전트 구축 경험을 공유했습니다.",
    },
  ] as AboutStrength[],
  talks: [
    {
      date: "2026.12",
      title: "에이전트, 개념부터 같이 정리해봐요 — 워크플로와 하네스, 도구",
      venue: "NAVER D2 · 글",
      link: "https://d2.naver.com/helloworld/3643442",
    },
    {
      date: "2026.09",
      title: "에이전트, 개념부터 같이 정리해봐요 — 워크플로우 · 하네스 · Context/Memory · MCP/A2A",
      venue: "NAVER D2 · 발표 영상",
      link: "https://d2.naver.com/helloworld/8118359",
    },
    {
      date: "2025.07",
      title: "AI 생산성 향상 외부 세미나",
      venue: "대웅제약 IDSTrust · 연사",
    },
    {
      date: "2025.06",
      title: "아이언맨 비긴즈 2 — MCP와 Agent 구축",
      venue: "Tech Meetup · 사내",
    },
    {
      date: "2025.04",
      title: "LLMOps를 활용한 LLM 엔지니어링",
      venue: "위키북스",
      link: "https://www.yes24.com/product/goods/145341599",
      isBook: true,
    },
    {
      date: "2025.04",
      title: "아이언맨 비긴즈 — MCP로 일도 정보도 더 스마트하게",
      venue: "Tech Meetup · 사내",
    },
    {
      date: "2024.08",
      title: "LLMOps를 위한 프롬프트 엔지니어링 도구 개발 경험기",
      venue: "NAVER D2 · 글",
      link: "https://d2.naver.com/helloworld/3344073",
    },
    {
      date: "2023.11",
      title: "데이터 품질 이슈로 발생하는 data downtime을 줄이자",
      venue: "NAVER D2 · 글",
      link: "https://d2.naver.com/helloworld/5766317",
    },
  ] as AboutTalk[],
  skills: [
    { cat: "Languages", items: ["Python", "Scala", "SQL", "Java"] },
    { cat: "Data Eng", items: ["Spark", "Airflow", "HDFS", "Elasticsearch"] },
    { cat: "Data Quality", items: ["Great Expectations", "DataHub"] },
    { cat: "AI · LLM", items: ["LangGraph", "LangChain", "MCP", "Langfuse"] },
    { cat: "Infra", items: ["Spring", "FastAPI", "Kubernetes", "S3"] },
  ] as AboutSkillRow[],
};
