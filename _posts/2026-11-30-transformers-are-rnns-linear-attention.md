---
title: "Transformers are RNNs 논문 정리: Linear Attention으로 빠르게 생성하기"
date: 2026-11-30 00:00:00 +0900
summary: "커널 feature map과 행렬곱의 결합법칙으로 attention을 선형화하고, causal masking을 recurrent state로 계산하는 방법을 살펴본다."
categories:
  - research
tags:
  - AI
  - Transformer
  - Attention
  - Linear Attention
  - RNN
  - Paper
source: "arXiv:2006.16236"
---

Transformer의 self-attention은 각 token이 다른 token을 직접 참고할 수 있게 한다. 하지만 sequence length가 길어질수록 모든 query와 key의 조합을 계산하는 비용이 빠르게 증가한다.

[Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention](https://arxiv.org/abs/2006.16236)은 attention의 유사도 함수를 바꾸고 행렬곱의 순서를 조정해 이 비용을 줄인다. 그리고 causal attention을 과거 정보를 누적하는 **recurrent state**로 표현한다.

이 글에서는 일반 attention에서 출발해 linear attention의 식을 유도하고, 이 식이 어떻게 RNN처럼 동작하는지 살펴본다.

## 1. Self-attention은 왜 비쌀까?

입력에서 만든 Query, Key, Value를 각각 $Q$, $K$, $V$라고 하자. 일반적인 scaled dot-product attention은 다음과 같다.

$$
\operatorname{Attention}(Q,K,V)=\operatorname{softmax}\left(\frac{QK^\top}{\sqrt{d}}\right)V
$$

$d$는 query와 key의 차원이다. 길이가 $N$인 sequence에서는 $QK^\top$가 $N\times N$개의 query–key 점수를 만든다. 각 query가 모든 key를 비교하므로 attention 연산량은 고정된 feature 차원에서 $O(N^2)$이다. 이 점수 행렬을 그대로 저장하는 일반적인 구현은 메모리도 $O(N^2)$가 필요하다.

Softmax는 각 query의 점수를 양수이고 합이 1인 가중치로 바꾼다. 그러나 **제곱 비용의 근본 원인은 모든 token 쌍을 비교하는 것**이다. Softmax만 제거하고 여전히 $QK^\top$를 먼저 계산한다면 비용은 여전히 $O(N^2)$이다. 반대로 정확한 softmax attention도 전체 행렬을 저장하지 않도록 구현할 수 있지만, 일반적인 전체 attention의 쌍별 계산량은 제곱으로 남는다.

## 2. Attention을 유사도의 가중 평균으로 보기

$i$번째 query의 출력을 따로 쓰면 attention은 다음 형태다.

$$
o_i=\frac{\sum_{j=1}^{N}\operatorname{sim}(q_i,k_j)v_j}
{\sum_{j=1}^{N}\operatorname{sim}(q_i,k_j)}
$$

일반적인 softmax attention에서는 유사도 함수가 다음과 같다.

$$
\operatorname{sim}(q,k)=\exp\left(\frac{q^\top k}{\sqrt d}\right)
$$

분자는 value의 가중합이고, 분모는 유사도 합으로 나누어 가중치를 정규화한다. 이 관점에서 보면 softmax만이 attention을 만드는 유일한 방법은 아니다. **다른 양의 유사도 함수**를 선택해도 정규화된 가중 평균을 만들 수 있다.

다만 함수를 바꾸면 모델이 계산하는 attention도 바뀐다. 아래의 linear attention은 일반 softmax attention을 정확하게 재현하는 변형이 아니다.

## 3. Kernel feature map으로 계산 순서 바꾸기

유사도 함수를 feature map $\phi$의 내적으로 표현할 수 있다고 하자.

$$
\operatorname{sim}(q,k)=\phi(q)^\top\phi(k)
$$

이 식을 attention에 대입하면 다음과 같다. 여기서 $q$, $k$, $v$는 열벡터로 둔다.

$$
o_i^\top=\frac{\sum_{j=1}^{N}\phi(q_i)^\top\phi(k_j)v_j^\top}
{\sum_{j=1}^{N}\phi(q_i)^\top\phi(k_j)}
$$

$\phi(q_i)$는 $j$에 따라 변하지 않는다. 따라서 합 밖으로 꺼내면 다음을 얻는다.

$$
o_i^\top=\frac{\phi(q_i)^\top\left(\sum_{j=1}^{N}\phi(k_j)v_j^\top\right)}
{\phi(q_i)^\top\left(\sum_{j=1}^{N}\phi(k_j)\right)}
$$

괄호 안의 두 합은 query와 무관하다. 따라서 전체 key와 value에 대해 한 번 계산한 뒤 모든 query가 공유할 수 있다. 각 query–key 쌍을 하나씩 만드는 대신, **key와 value를 먼저 결합**하는 것이 핵심이다.

Feature map의 차원을 $r$, value 차원을 $d_v$라고 하면 첫 번째 합은 $r\times d_v$ 행렬이고 두 번째 합은 $r$차원 벡터다. 전체 attention 계산은 대략 $O(Nrd_v)$이며, $r$과 $d_v$를 고정하면 sequence length에 대해 $O(N)$이다. 작은 차원 상수가 공짜라는 뜻은 아니므로 실제 속도는 차원, 구현과 하드웨어에 따라 달라진다.

> 양수이고 대칭인 모든 유사도 함수가 곧바로 위와 같은 feature map을 갖는 것은 아니다. 이 유도에는 내적으로 분해할 수 있는 유사도와 효율적으로 계산할 수 있는 유한 차원 feature map이 필요하다.

## 4. 왜 ELU + 1을 사용할까?

논문에서 실험에 사용한 feature map은 다음과 같다.

$$
\phi(x)=\operatorname{elu}(x)+1=
\begin{cases}
x+1 & x>0,\\
e^x & x\leq 0.
\end{cases}
$$

벡터의 각 원소에 적용하면 결과가 양수이므로 $\phi(q)^\top\phi(k)$도 양수다. 따라서 유사도를 정규화한 가중 평균을 만들 수 있다. 실제 구현에서는 작은 분모로 인한 수치 문제를 완화하기 위해 안정화 항을 고려해야 한다.

논문은 ReLU 대신 ELU를 선택한 이유로 음수 입력에서도 기울기를 0으로 만들지 않는다는 점을 든다. 음수 구간의 기울기는 $e^x$이므로 0은 아니지만, 입력이 매우 작으면 기울기도 매우 작아질 수 있다.

또한 이 feature map은 softmax의 지수 유사도와 다르다. 논문에 따르면 정확한 지수 커널에 대응하는 feature map은 무한 차원이므로, 위처럼 작은 유한 차원의 정확한 분해로 일반 softmax attention을 그대로 계산하는 것은 불가능하다.

## 5. Causal masking: 미래를 보지 않기

Autoregressive 생성에서는 현재 위치가 미래 token을 참고하면 안 된다. 그래서 $i$번째 query는 $j\leq i$인 key와 value만 사용한다. Linear attention에도 같은 조건을 적용하면 합의 범위가 $1$부터 $i$까지로 바뀐다.

$$
o_i^\top=\frac{\phi(q_i)^\top\left(\sum_{j=1}^{i}\phi(k_j)v_j^\top\right)}
{\phi(q_i)^\top\left(\sum_{j=1}^{i}\phi(k_j)\right)}
$$

각 위치마다 이 합을 처음부터 다시 계산하면 효율을 잃는다. 대신 다음 두 누적 상태를 정의한다.

$$
S_i=\sum_{j=1}^{i}\phi(k_j)v_j^\top,\qquad
z_i=\sum_{j=1}^{i}\phi(k_j)
$$

새 token이 들어올 때 현재 key와 value만 더하면 상태가 갱신된다.

$$
S_i=S_{i-1}+\phi(k_i)v_i^\top,\qquad
z_i=z_{i-1}+\phi(k_i)
$$

이제 출력은 다음과 같다.

$$
o_i^\top=\frac{\phi(q_i)^\top S_i}{\phi(q_i)^\top z_i}
$$

현재 token의 key와 value를 상태에 먼저 더하고 query로 읽으므로, 현재 위치까지는 볼 수 있고 미래 위치는 볼 수 없다. 패딩이 있다면 패딩 위치의 key와 value가 상태에 더해지지 않도록 별도로 처리해야 한다.

## 6. 왜 제목이 Transformers are RNNs일까?

위 식은 RNN의 관점에서 읽을 수 있다.

```text
이전 상태 (S, z) + 현재 key, value → 새 상태 (S, z)
새 상태 + 현재 query → 현재 attention 출력
```

$S_i$와 $z_i$가 지금까지의 정보를 담는 hidden state 역할을 한다. 생성 시에는 과거의 모든 key와 value를 다시 불러오는 대신 이 상태를 갱신한다. 상태 크기는 head당 $O(rd_v+r)$로, feature 차원이 고정되어 있다면 생성된 sequence length에 의존하지 않는다. 각 생성 step의 attention 계산도 길이에 대해 일정하다.

이는 **linear attention을 사용하는 Transformer가 recurrent하게 계산될 수 있다**는 의미다. 모든 일반 softmax Transformer가 같은 크기의 상태로 정확하게 변환된다는 주장은 아니다. Softmax attention의 KV cache는 개별 과거 token을 보존하는 반면, 여기서는 과거 정보가 고정 크기 상태에 합쳐진다. 따라서 과거 정보를 개별적으로 되찾는 능력에는 차이가 생길 수 있다.

학습 시에도 모든 중간 $S_i$를 그대로 저장하는 단순 구현은 메모리를 많이 쓸 수 있다. 논문은 누적합을 이용한 별도의 역전파를 제안한다. 논문의 알고리즘은 분자의 순전파와 역전파를 설명하며, 실제 정규화된 출력에는 분모도 필요하다. 생성 중 고정 크기 상태라는 설명을 전체 학습 메모리가 sequence length와 무관하다는 뜻으로 받아들이면 안 된다. 입력, 출력과 학습에 필요한 다른 activation은 여전히 길이에 따라 늘어난다.

## 7. 실험 결과는 무엇을 보여줄까?

![Sequence length에 따른 attention 순전파와 역전파 시간 및 GPU 메모리 비교]({{ '/assets/images/blog/linear-transformers/complexity.png' | relative_url }})

*논문 Figure 1. 합성 입력에서 순전파와 역전파의 시간 및 GPU 메모리를 비교했다.*

논문의 실험에서는 sequence length가 늘어날수록 linear attention의 시간과 메모리 증가가 일반 softmax 구현보다 완만했다. 이는 논문에서 사용한 구현과 하드웨어에서의 측정이다.

이미지를 픽셀 단위로 autoregressive 생성한 실험도 있다. Bits/dim은 낮을수록 좋으며, images/sec는 처리량이다.

| 데이터셋 | 방법 | Bits/dim | Images/sec |
| --- | --- | ---: | ---: |
| MNIST | Softmax | 0.621 | 0.45 |
| MNIST | Linear | 0.644 | 142.8 |
| CIFAR-10 | Softmax | 3.47 | 0.004 |
| CIFAR-10 | Linear | 3.40 | 17.85 |

논문 표의 처리량 기준으로 linear 모델은 각각 317배, 4,462배였다. 다만 이 비교의 softmax 기준은 KV cache를 재사용하지 않는 구현이다. 논문 부록의 CIFAR-10 KV cache 사용 기준은 0.32 images/sec로, linear 모델과의 차이는 약 56배다. 또한 CIFAR-10 실험에서 모델들은 같은 7일 동안 학습했지만 linear 모델이 더 많은 epoch를 수행했고, 배치 크기도 달랐다. 따라서 이 숫자를 모든 구현에서 보장되는 속도 향상이나 동일 학습 조건에서의 품질 우위로 해석해서는 안 된다.

## 정리

Linear attention의 출발점은 attention을 정규화된 유사도 가중합으로 보는 것이다. 논문은 유사도를 feature map의 내적으로 정의하고, 결합법칙을 이용해 query–key 점수 행렬 대신 key–value의 합을 먼저 계산한다.

Causal masking에서는 이 합을 과거부터 현재까지 누적한다. 그 결과 생성 단계에서 고정 크기 상태를 갱신하는 RNN 형태로 계산할 수 있다. 대신 사용하는 유사도와 과거 정보를 저장하는 방식이 일반 softmax attention과 달라진다는 점이 핵심적인 차이다.

## 참고 자료

- [Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention](https://arxiv.org/abs/2006.16236)
- [[ICML 2020] Transformers are RNNs 정리](https://jinyongyun.tistory.com/7)
