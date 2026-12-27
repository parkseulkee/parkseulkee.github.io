---
date: '2024-10-01'
title: DDA 파이프라인 최적화 — Shapley Value 연산을 분산 처리로 전환한 이야기
subtitle: Broadcast Variable + mapPartitions로 Driver 메모리 75% 절감
categories: data-engineering
tags: [Spark, 성능최적화]
---

대규모 쇼핑 이벤트 데이터 기반의 DDA(Data-Driven Attribution) 파이프라인에서, Shapley Value 기여도 모델 생성 단계의 성능 병목을 해결한 과정을 정리합니다. 단순히 "빨라졌다"는 결과보다, Spark의 분산 아키텍처를 어떻게 활용하여 병목을 해결했는지에 초점을 맞추었습니다.

## Shapley Value 기여도 산출 원리

프로젝트에서는 Google Fractribution을 참고해 채널별 한계 기여도를 계산했습니다. 정확한 Shapley Value는 가능한 모든 참여 순서에서 한계 기여도를 평균합니다. 아래 코드는 파이프라인의 병목을 설명하기 위해 **관측한 경로에서 한 번에 한 접점을 제거하는 계산**으로 단순화했습니다.

1. 하나의 전환 경로(Path)에서 각 채널을 하나씩 제외한 <strong>Counterfactual Path</strong>를 만든다
2. 원래 경로의 전환 확률과 Counterfactual Path의 전환 확률 차이를 구한다 — 이것이 <strong>한계 기여도(Marginal Contribution)</strong>
3. 각 채널의 한계 기여도를 정규화(Normalize)하여 합이 1이 되도록 분배한다
4. <strong>모든 경로에 대해 반복</strong>한다

아래는 Marginal Contribution을 구하는 과정입니다. Path Summary Table에서 원래 경로와 채널을 하나씩 제외한 Counterfactual Path의 전환 확률 차이를 계산합니다.

![Marginal Contribution 계산 과정 — Google Fractribution Slides](/images/blog/fractribution-shapley-calculation.png)

여기서 핵심 문제는, Counterfactual Path의 전환 확률을 구하려면 <strong>전체 Path Summary Table(경로별 전환/비전환 집계)</strong>을 참조해야 한다는 것입니다. 즉, 모든 경로의 기여도 연산이 하나의 거대한 참조 테이블에 의존하는 구조입니다.

---

## 최적화 전: Driver 중심의 순차 처리

기존 구현은 Google Fractribution 레퍼런스와 동일하게, Path Summary Table을 하나의 Map 객체로 Driver 메모리에 올린 뒤, <strong>단일 프로세스에서 모든 경로를 순차적으로 순회</strong>하며 기여도를 계산하는 방식이었습니다.

```scala
// [Before] Sequential processing on Driver's single Task
// pathSummaryMap: Map[List[String], Double] — conversion probability per path

pathSummaryMap.iterator.flatMap { case (path, probability) =>
  // Create counterfactual paths by removing each channel one by one
  // → requires lookup against the entire pathSummaryMap
  val marginalContributions = path.indices.map { i =>
    val counterfactualPath = path.patch(i, Nil, 1)  // remove i-th channel
    val baseProb = probability
    val counterfactualProb = pathSummaryMap.getOrElse(counterfactualPath, 0.0)
    baseProb - counterfactualProb  // marginal contribution
  }

  val total = marginalContributions.sum
  if (total > 0.0) {
    // normalize: fractional attribution per channel
    path.zipWithIndex.map { case (channel, idx) =>
      (path.mkString(">"), channel, marginalContributions(idx) / total)
    }
  } else Nil
}.toList
```

분산 환경인 Spark를 사용함에도 불구하고 실제 핵심 연산은 Driver의 단일 Task에서 순차적으로 수행되는 구조였습니다. 이는 사실상 <strong>분산 처리를 하지 않는 것과 동일</strong>합니다.

<strong>문제점:</strong>
- <strong>Driver Memory 병목</strong> — Path Summary Table과 모든 연산 결과가 Driver 메모리에 적재되어, 데이터 규모가 커질수록 `java.lang.OutOfMemoryError: GC overhead limit exceeded` 발생 (8GB 할당 필요)
- <strong>Single Thread 연산</strong> — Executor 클러스터가 있어도 CPU 자원 활용도가 극도로 낮음
- <strong>확장성 부재</strong> — 데이터량 증가 시 driver-memory를 계속 늘려야 하며, 언젠가 한계에 도달하는 구조적 문제

---

## 최적화 후: Broadcast Variable + mapPartitions 기반 분산 설계

참조 테이블을 공유하고 경로별 계산을 분산했습니다.

### ① Broadcast Variable — 참조 테이블을 전역 공유

경로별 전환 확률을 집계한 작은 참조 테이블을 Driver에 모아 브로드캐스트했습니다. Executor에 캐시된 값을 여러 태스크가 재사용할 수 있습니다.

### ② mapPartitions — 연산을 Executor로 분산

각 파티션의 시작 지점에서 참조 테이블을 한 번 가져오고, 파티션 안에서 경로를 하나씩 읽으며 기여도를 계산합니다.

```scala
import spark.implicits._

// pathSummaryRdd: RDD[(List[String], Double)]
val pathSummaryMap: Map[List[String], Double] =
  pathSummaryRdd.collectAsMap().toMap
val broadcastPathSummary = spark.sparkContext.broadcast(pathSummaryMap)

// 2. Build DataFrame from path data
val pathsDf = pathSummaryRdd.toDF("path", "probability")

// 3. Parallel computation on Executors via mapPartitions
val resultDf = pathsDf.mapPartitions { partition =>
  // Reuse the broadcast lookup table within this partition
  val summaryTable = broadcastPathSummary.value

  partition.flatMap { row =>
    val channels = row.getSeq[String](0).toList
    val path = channels.mkString(">")
    val baseProb = row.getAs[Double]("probability")

    // create counterfactual paths and lookup probabilities from summaryTable
    val marginalContributions = channels.indices.map { i =>
      val counterfactualPath = channels.patch(i, Nil, 1)
      val counterfactualProb = summaryTable.getOrElse(counterfactualPath, 0.0)
      baseProb - counterfactualProb
    }

    val total = marginalContributions.sum
    if (total > 0.0) {
      channels.zipWithIndex.map { case (channel, idx) =>
        (path, channel, marginalContributions(idx) / total)
      }
    } else Nil
  }
}.toDF("path", "channel", "attribution")
```

**Driver에 모으는 데이터의 범위**가 달라졌습니다. 집계한 경로별 전환 확률은 `collectAsMap()`으로 모읍니다. 용량이 더 큰 채널별 계산 결과는 Executor에서 다음 단계로 넘깁니다.

---

## 결과

Executor 설정을 동일하게 유지하고 Driver 메모리 할당량과 처리 시간을 비교했습니다.

```
--conf spark.dynamicAllocation.enabled=true
--conf spark.dynamicAllocation.maxExecutors=200
--conf spark.dynamicAllocation.minExecutors=1
--executor-memory 4g
--executor-cores 3
```

| 항목 | 수정 전 | 수정 후 |
|------|---------|---------|
| <strong>처리 방식</strong> | Driver 단일 Task 순차 처리 | Executor N개 Task 분산 처리 |
| <strong>Driver Memory</strong> | 8GB (OOM 위험) | 2GB (안정) |
| <strong>메모리 절감</strong> | — | <strong>75% 절감</strong> |
| <strong>처리 시간</strong> | 불안정 (OOM 발생) | <strong>90초 이내</strong> |
| <strong>확장성</strong> | driver-memory 수동 증설 필요 | 경로별 연산을 여러 Executor에 분산 |

Driver 메모리 할당량을 8GB에서 2GB로 줄여 같은 클러스터에서 동시에 실행할 수 있는 배치 작업의 여유를 확보했습니다.

이 방식은 **집계한 참조 테이블이 Driver와 각 Executor의 메모리에 들어갈 때** 효과가 있습니다. 경로 종류가 크게 늘어나면 테이블 크기와 전송 비용을 측정하고 분산 조인도 검토해야 합니다.
