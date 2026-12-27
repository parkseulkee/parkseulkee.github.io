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
  role: "DATA ENGINEER · AI AGENT BUILDER",
  email: "qud9787@gmail.com",
  github: "https://github.com/parkseulkee",
  githubLabel: "github.com/parkseulkee",
  linkedin: "https://www.linkedin.com/in/seulkeepark1709/",
  linkedinLabel: "linkedin/seulkeepark1709",
  intro:
    "네이버에서 쇼핑과 플레이스 데이터를 다뤄 온 데이터 엔지니어입니다. 광고 프로덕트에서는 광고주를 위한 AI 에이전트 ‘애즈 어시스턴트’의 초기 설계부터 개발, 배포까지 맡았습니다.",
  highlights: [
    { label: "저서", value: "1권", desc: "LLMOps 기술서 출간" },
    { label: "발표", value: "6회+", desc: "사내외 기술 발표" },
    { label: "전문", value: "Data+AI", desc: "데이터 제품 · AI 에이전트" },
  ] as AboutHighlight[],
  strengths: [
    {
      key: "AI Agent",
      title: "광고주를 위한 애즈 어시스턴트",
      link: "/projects/ads-assistant/",
      desc: "광고주가 “이번 주엔 왜 클릭이 줄었지?”라고 물으면, 광고 성과와 설정 변경 내역을 함께 살펴보고 원인과 개선 방법을 제안하는 에이전트를 만들었습니다.",
    },
    {
      key: "AI Tools",
      title: "사내 데이터 분석 도구",
      link: "/projects/data-analysis-agent/",
      desc: "비개발자가 자연어로 데이터를 분석할 수 있는 사내 에이전트와 주요 지표의 변동 원인을 짚어 주는 AI 리포트를 만들었습니다.",
    },
    {
      key: "Data Product",
      title: "BizAdvisor 통계 서비스 개발 경험",
      link: "/projects/bizadvisor/",
      desc: "클릭·결제·광고·노출 데이터를 판매와 유입 관점으로 묶어, 사업자가 어떤 경로로 고객을 얻었는지 확인할 수 있는 통계 서비스를 만들었습니다.",
    },
    {
      key: "공유",
      title: "기술 발표와 저술",
      link: "/work/llmops-activity/",
      desc: "팀에서 실험한 내용을 네이버 Tech Meetup과 외부 세미나에서 발표하고, NAVER D2와 책에 정리합니다.",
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
    { cat: "Languages", items: ["Scala", "Python"] },
    { cat: "Data Eng", items: ["Spark", "Airflow", "HDFS", "Elasticsearch"] },
    { cat: "Data Quality", items: ["Great Expectations", "DataHub"] },
    { cat: "AI · LLM", items: ["LangGraph", "LangChain", "MCP", "프롬프트"] },
    { cat: "Infra", items: ["Spring", "FastAPI", "Kubernetes", "S3"] },
  ] as AboutSkillRow[],
};
