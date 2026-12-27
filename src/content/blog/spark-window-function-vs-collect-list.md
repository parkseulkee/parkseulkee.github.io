---
date: '2020-03-04'
title: "세션화 작업에서 OOM 위험을 줄인 방법 — Window Function"
subtitle: "collect_list + UDF의 메모리 집약적 구조를 Window Function으로 전환한 이유"
categories: data-engineering
tags: [Spark, 성능최적화]
---

사용자 행동 로그를 분석하다 보면 세션화(Sessionization)나 전환 경로(Conversion Path) 분석처럼 유저별로 이벤트를 시간순으로 정렬해 처리해야 하는 경우가 많습니다. 이때 가장 먼저 떠오르는 직관적인 방법은 `groupBy`로 유저를 묶고 `collect_list`로 이벤트들을 리스트화하여 UDF에서 처리하는 방식입니다.

하지만 데이터 규모가 커지고, 특정 유저에게 로그가 쏠리는 <strong>데이터 스큐(Skew)</strong> 상황이 발생하면 이 방식은 <strong>Executor OOM(Out Of Memory)</strong>으로 이어질 수 있습니다. 왜 그럴까요? 그리고 왜 <strong>Window Function</strong>이 그 대안이 될 수 있을까요?

---

## `groupBy` + `collect_list`가 위험한 이유: 메모리 집약적 구조

Spark의 `collect_list`는 한 사용자에 속한 이벤트를 모아 배열을 만듭니다. 사용자 한 명의 이벤트가 수십만 건이면 최종 배열을 만드는 태스크가 그만큼 많은 데이터를 처리해야 합니다. UDF에 배열을 넘길 때도 변환과 복사 비용이 추가될 수 있습니다.

문제는 **가장 큰 사용자 한 명의 기록**입니다. 전체 데이터량이 비슷해도 특정 사용자에게 로그가 몰리면 그 사용자를 처리하는 태스크의 메모리 부담과 실행 시간이 커집니다.

## 세션 경계를 행마다 계산하기

세션화에서 필요한 건 바로 앞 이벤트와의 시간 차이였습니다. 그래서 사용자별로 이벤트를 시간순으로 정렬하고 다음 두 단계로 나눴습니다.

1. `LAG`로 직전 이벤트 시각을 가져옵니다. 첫 이벤트이거나 이전 이벤트와의 간격이 기준을 넘으면 새 세션의 시작으로 표시합니다.
2. 사용자별로 그 표시를 `SUM OVER`로 누적합니다. 같은 누적값을 가진 이벤트는 같은 세션에 속합니다.

예를 들어 기준이 30분이고 이벤트가 10시, 10시 5분, 11시에 발생했다면 시작 표시는 `1, 0, 1`이고 세션 번호는 `1, 1, 2`가 됩니다. 시각이 같은 이벤트가 있다면 정렬 조건에 이벤트 ID 같은 고유한 값을 더해 순서를 고정합니다.

## 윈도 함수도 메모리를 씁니다

여기서 줄인 것은 **세션을 구하기 위해 전체 이벤트 배열을 생성하는 비용**입니다. 윈도 함수의 논리적 계산 범위와 Spark가 실행 중 보관하는 데이터 크기는 다릅니다.

Spark의 `WindowExec`는 같은 키에 속한 행을 모아 처리합니다. 정렬이나 버퍼링 과정에서 일부 데이터를 디스크로 내보낼 수 있지만, 사용자가 많거나 한 키에 데이터가 몰리면 여전히 메모리 부족과 지연이 생길 수 있습니다.

[BizAdvisor 파이프라인](/projects/bizadvisor/)에서는 이벤트가 과도하게 많은 사용자에 대해 임계치를 두고 세션을 분리하는 규칙도 적용했습니다. 실제 운영에서는 Spark UI에서 태스크별 처리 시간과 디스크 유출량(Spill)을 함께 확인하는 게 좋습니다.

## 참고 자료

- [Spark SQL 윈도 함수와 프레임](https://spark.apache.org/docs/latest/sql-ref-syntax-qry-select-window.html)
- [WindowExec의 그룹 처리 방식](https://github.com/apache/spark/blob/master/sql/core/src/main/scala/org/apache/spark/sql/execution/window/WindowExec.scala)
- [collect_list의 집계 버퍼와 메모리 사용](https://github.com/apache/spark/blob/master/sql/catalyst/src/main/scala/org/apache/spark/sql/catalyst/expressions/aggregate/collect.scala)
