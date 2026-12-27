---
date: '2024-01-21'
title: Open Source LLM
subtitle: LLaMA, Alpaca, Vicuna
categories: LLM
tags: [llm, open-source-llm]
---

> **2026년 12월 업데이트** · 2024년 초에 정리한 초기 공개 모델들의 계보입니다. 모델마다 가중치의 사용·재배포 조건이 다릅니다. 이용 조건과 평가 자료는 아래 공식 링크에서 확인할 수 있습니다.

ChatGPT 를 시작으로 많은 LLM 들이 탄생하고 있다.
그 중에서도 오늘은 Open source LLM 을 다뤄보려한다.

## LLaMA(Large Language Model Meta AI)

`LLaMA` 는 Meta AI 에서 공개한 LLM 이다.
- `알파카(Alpaca)`, `비큐냐(Vicuna)` 등의 파생형 모델들의 탄생들에 기여
- 폐쇄형 소스 모델의 적절한 대체재

![](https://velog.velcdn.com/images/srk/post/0af1695a-93f7-49ea-919b-2e675ce5d184/image.png)

최근 구글의 최대의 경쟁자는 OpenAI가 아닌 오픈소스 AI라고 주장하는 구글 내부 문서가 공개 유출되었다. 문서 중에 일부를 발췌했는데, 아래와 같다고 합니다. 비슷한 이유로 관련 종사자들이 `Open source LLM` 에 열광하는 이유가 아닐까 생각이 듭니다.

![](https://velog.velcdn.com/images/srk/post/6f315ae3-5b4b-4634-a769-96394dac60a4/image.png)
> 이와 같은 주장의 배경에는 Meta의 LLaMA가 한정적인 researcher들에게 공개된 후, 마치 캄브리아기 대폭발을 연상시키듯 LLaMA를 기반한 오픈소스 AI 모델들이 탄생하고 있기 때문이다. 유출된 구글 내부 문건은 Vicuna-13B의 결과를 인용하면서 LLaMA-13B 기반 Vicuna-13B가 구글의 Bard와 거의 차이가 없는 성능 결과를 보이며, 더 작은 비용과 파라미터로 이를 달성하고 있다는 점을 지적하고 있다.

2023년 7월 Meta는 [Llama 2](https://ai.meta.com/blog/llama-2/)를 공개했다. 7B, 13B, 70B 세 가지 크기로 나왔고 대화에 맞게 조정한 Chat 버전도 있다. 연구와 상업적 사용에 적용되는 조건은 [모델 카드와 커뮤니티 라이선스](https://huggingface.co/meta-llama/Llama-2-7b-hf)에서 확인할 수 있다.

- [Hugging Face에서 Llama 2 사용하기](https://huggingface.co/blog/llama2)
- [Meta의 모델 목록](https://huggingface.co/meta-llama) · [Llama Guard](https://github.com/meta-llama/PurpleLlama/tree/main/Llama-Guard)

## Alpaca

- [Alpaca: A Strong, Replicable Instruction-Following Model](https://crfm.stanford.edu/2023/03/13/alpaca.html)
- [https://github.com/tatsu-lab/stanford_alpaca](https://github.com/tatsu-lab/stanford_alpaca)
- 스탠퍼드 대학의 CRFM (Center for Research Foundation Models)는 학술 연구 목적으로 Meta의 LLaMA-7B 모델을 finetuning한 Alpaca라는 모델을 공개했다.


![](https://velog.velcdn.com/images/srk/post/1b60f88f-279e-4db0-abcd-3cfe7293cc88/image.png)
- pretrained language model : LLaMA 7B
- high-quality instruction-following data
    - [self-instruct](https://github.com/yizhongw/self-instruct) 를 시드로 GPT-3.5(text-davinci-003) 에게 ICL 로 전달하여 instructions 을 생성하도록 함 (self-instruction)

모델의 모든 파라미터를 다시 학습하는 데 필요한 자원을 줄이기 위해 LoRA를 적용한 [Alpaca-LoRA](https://github.com/tloen/alpaca-lora) 실험도 있었다.

## Vicuna

[초기 Vicuna-13B](https://www.lmsys.org/blog/2023-03-30-vicuna/)는 LLaMA를 기반으로 한 챗봇이다. UC Berkeley, UCSD, CMU, MBZUAI 연구진이 ShareGPT에 공개된 대화로 모델을 미세 조정했다. [ShareGPT](https://sharegpt.com/)는 당시 ChatGPT 대화를 공유하는 데 쓰였고 지금은 운영이 종료됐다.

![](https://velog.velcdn.com/images/srk/post/ebc3caae-4c00-416c-84af-64f4e3399e5a/image.png)

이후 Vicuna 1.5에는 Llama 2가 쓰였다. 버전과 실행 방법은 [FastChat](https://github.com/lm-sys/FastChat)에서 확인할 수 있다.

## 모델 평가 자료

- [Arena 리더보드](https://arena.ai/leaderboard)에서 사용자 선호도에 따른 모델별 순위를 볼 수 있다.
- [Hugging Face Open LLM Leaderboard](https://huggingface.co/spaces/open-llm-leaderboard/open_llm_leaderboard)에서 공개 모델의 과거 벤치마크 결과를 찾아볼 수 있다.
