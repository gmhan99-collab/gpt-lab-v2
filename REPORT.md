# REPORT — mini GPT LLM 구현

코드를 길게 복사하지 말고, 구현할 때 판단한 내용과 검증 근거를 작성합니다.

## 0. 반·팀원

| 반 | 팀명 | 팀원 | 구현·리뷰 방식 |
|---|---|---|---|
| 302 | 7 | 한정민 | 각자 구현, 각자 리뷰|
| 302 | 7 | 송래혁 | |
| 302 | 7 | 박찬 | |

---

## 1. 전체 흐름

text -> token -> Dataset -> attention -> GPT -> loss·classification이 어떻게 연결되는지 설명합니다.
대표 tensor 상태는 `python tools/selfcheck.py --day 7 --trace`로 확인할 수 있습니다.

```text
text
-> UTF-8 bytes / BPE token IDs
-> next-token Dataset (input, target)        (B, T) / (B, T)
-> tok_emb + pos_emb                         (B, T, C)
-> causal multi-head self-attention          (B, H, T, T) -> (B, T, C)
-> TransformerBlock x N                      (B, T, C)
-> final_norm -> out_head                    (B, T, V)
-> cross entropy loss / 다음 token 생성
-> out_head 교체 -> 마지막 non-pad 위치 logits (B, 2)
```

설명:  텍스트 → BPE 토크나이저 → 토큰 ID → Dataset → Transformer block start → Attention → FFN → Transformer block end → Final_norm → loss 계산 → 다음 토큰 생성

![alt text](gpt-model-pic.png)

---
우리 프로젝트의 규모

| 항목 | Smoke | Light | Basic | (참고) gpt2-small |
|---|---:|---:|---:|---:|
| **임베딩 차원 (emb_dim)** | 64 | 128 | 192 | 768 |
| **트랜스포머 블록 반복 (n_layers, 그림의 N×)** | 2 | 2 | 4 | 12 |
| 헤드 수 (n_heads) | 4 | 4 | 6 | 12 |
| 헤드당 차원 (emb_dim / n_heads) | 16 | 32 | 32 | 64 |
| vocab_size | 300 | 1,000 | 3,000 | 50,257 |
| context_length | 32 | 64 | 128 | 1,024 |
| 총 파라미터 | 140,160 | 660,224 | 2,954,112 | 124M |

---
- Text Tokenizer  
 입력 텍스트를 UTF-8 인코딩해서 바이트 단위로 쪼갠다.
UTF-8의 256개 바이트를 조합하면 존재하는 모든 문자, 특수문자, 이모지 등이 표현 가능하다.
따라서 학습 전 초기 vocab 크기가 작고, OOV가 없다. encode("utf-8"), decode("utf-8")로 구현이 쉽다는 장점이 있다.
이후 BPE-merge 과정을 거쳐 완성된 한 줄의 바이트 토큰들을 다음 층에 넘긴다.  
- Token Embedding Layer (Batch_size, context_length, emb_dim)  
Token Embedding은, 학습 가능한 행렬 W 하나다. 이 층에서는 토큰 ID에 해당하는 행을 꺼내는 일만 한다.
다음 층에 바로 넘기지는 않는다.
- Positional Embedding Layer (context_length, emb_dim)  
Positional Embedding도 마찬가지로 학습 가능한 행렬 W 하나다.  이 층에서는 입력 내용은 보지 않고 위치 T만 보므로 어떤 문장이든 같은 위치에는 같은 벡터가 더해진다.
이 층은, 같은 ID의 토큰이 위치에 따라 다르게 해석될 수 있음을 고려해 토큰별 위치를 고려하기 위해 존재한다.
위치 정보를 꺼내서 x = tok_emb + pos_emb를 계산한 후 다음 층에 넘긴다.
- Dropout
주된 목적은 특정 feature에 의존해서 학습되는 걸 막는 데 있다.
nn.Dropout(0.1)과 같이 작성하면, 10%확률 랜덤하게 마스킹되는데, 어떤 칸이 가려질지 모델 입장에서 가려질지 모르니 모델은 정보를 여러 칸에 나눠 담게 된다.
그림에선 Dropout이 총 3군데 있고, 각각 지우는 대상만 다르다.
Embedding 직후엔 tok + pos 벡터의 원소를, attention 내부에선(그림에 없음) attention weight를, 블록의 두 군데에선 각각 attention과 FFN의 출력을 가린다.
- LayerNorm 1
우리 구현은 기본적으로 Pre-LN이기 때문에, shortcut이 아닌 서브 레이어로 가는 쪽만 정규화한다. LN1에서는 Attention으로 가는 쪽만 정규화한다.
토큰마다 전체 숫자의 평균을 빼고 표준편차로 나눈다. 결과는 평균 0, 표준편차 1이다.
평균 0, 표준편차 1로 모두 바꿔 버리면 출력이 단조로워질 수 있기 때문에, scale/shift로 재배치한다.
층을 지날수록 residual stream이 커지는데, 정규화 덕분에 attention은 항상 같은 크기의 입력을 받는다.
- Masked Multi-head Attention  
현재 과정까지만 거친 모델은 기본적으로 문맥을 파악하지 못한다. 내 내용이 상대의 내용과 어느 정도로 참고해야 하는지 학습시켜야 한다. 그 반대 방향의 경우도 마찬가지다.
우리 모델은 Multi-head Attention이다. 한 Head 안에선 입력 x를 Q, K, V로 투영하고, **Head를 분리**하여 계산한다.
멀티헤드의 장점은, 토큰 사이의 관계를 여러 시각으로 바라볼 수 있다는 데 있다. 헤드를 하나만 두면, 주어적 관점, 명사적 관점, 시간 or 공간적 관점에서 보아야 하는 내용들을 하나의 벡터에 담아 표현해야 해서 정보가 뭉개질 수 있다.
하지만 토큰의 임베딩 벡터를 헤드의 수(하이퍼파라미터)로 나누어 계산하기 때문에 헤드 하나하나의 dot product 스케일 자체가 줄어들게 되고, 그 결과 헤드 하나의 표현력은 감소하게 된다.
어느 정도 규모까지는 헤드의 수를 늘려서 맥락을 학습하도록 하는 게 학습에 좋은 결과를 준다. 다만 헤드를 늘린다고 항상 성능이 좋아지는 건 아니고, 헤드 수를 줄였을 때도 성능이 오히려 좋아졌다는 연구 결과도 있다.
- Dropout + shortcut
Dropout층은 앞에서 설명한대로 학습 성능의 향상을 목적으로 한다. 다만, shortcut으로 전달되는 원본 x는 건들지 않는다.
12개의 트랜스포머 층을 거치고 나면, 역전파로 전달해야 하는 gradient가 먼 층에는 영향을 주지 못하고 소멸될 수 있다. 이 문제를 해결하기 위해 각 층에서 원본 x를 다음 층에 전달한다. 
이 x는 gradient를 계산할 때 미분되어도 항등행렬 I로 남아 다음 층에 그대로 전달되기 때문에 gradient를 보존할 수 있다.
- Feed Forward  
토큰 벡터 하나하나를 따로 가공하는 2층 MLP다. Attention과의 차이점은, attention이 토큰 사이의 정보를 옯겼다면 FFN은 각 토큰이 모아 온 정보를 토큰 내에서 가공한다는 데 있다.
우리 모델에서는 벡터의 규모를 4배 늘리고 계산한 뒤 다시 합치는 방식으로 구현되었다.
기조의 Attention만으로는 비-선형 변환이 부족하다. Attention의 출력은 V의 가중 평균이고, 비선형인 부분은 softmax뿐이다. 따라서 attention층만 쌓는 것으로는 표현력이 증가하지 않는다. 실제로 MLP와 residual없이 attention만 쌓으면 층이 깊어질수록 표현들이 서로 같아지는 rank collapse가 발생한다는 연구가 있다. ("Attention is not all you need" 2021, Dong et al.)
- Final LayerNorm  
우리는 Pre-LN 방식을 사용한다고 하지 않았는가? 따라서 마지막 트랜스포머 블록 층을 통과한 출력은 정규화되지 않은 모양이다. 
out_head는 Linear이므로 logits는 입력 크기에 비례한다. logits가 c배가 되면 softmax는 온도를 1/c로 바꾼 것과 같다. 즉, shortcut stream크기가 곧 모델의 자신감이 되어 버린다. 같은 근거로도 몇 배 더 확신하는 예측을 하게 된다. 크기는 내용과 무관하게 층을 지나며 쌓인 부산물임에도 불구하고.
- Linear Output Layer  
최종 정규화까지 마친 logits를 vocab 각각의 점수로 바꾸는 층이다. 우리가 처음에 토큰을 벡터 형태로 바꿨듯이, 벡터를 다시 토큰으로 변환해야 최종 출력이라 할 수 있는게 나온다.
MNIST에서 했던 것처럼, logits를 확률로 바꾸고, 그 확률에서 loss를 계산해 back-propagation으로 전달한다.



## 2. 핵심 구현

판단한 지점과 틀리기 쉬운 부분을 씁니다.

### 2.1 BPE (`get_pair_counts`, `merge_pair`, `train`)  
- [5, 5, 5]처럼 인접한 토큰이 여러 번 등장하더라도 한 번만 merge해야 하는 경우가 있다. 따라서 토큰들을 순회하며 merge됐다면 두 칸 뛰어넘는 방식으로 작성해야 한다.
### 2.2 Dataset (`GPTDatasetV1`)·Embedding  
```python
torch.arange(T, device = in_idx.device)
```
현재 학습 환경이 노트북의 CPU고, CPU에 텐서를 만드는 arange 특성 상, 학습 기본 디바이스가 GPU일 경우 다른 하드웨어 간 연산을 수행할 수 없다는 오류 발생할 수 있음. 지금 환경에선 발생하지 않겠지만, 조용한 오류로 남을 수 있음.
### 2.3 Attention (single-head, causal multi-head)  
- Transpose(1, 2)처럼 특정 축을 전치하는 건 범용적이지 못함. 앞의 축이 몇 개든 상관 없이 뒤에서 두 번째, 세 번째 축을 전치하고 싶다면 Transpose(-2, -1)같은 방법을 써야 함.
- (B, T, d_out)을 (B, H, T, D)로 바로 view하는 것.  
임베딩 벡터 차원을 H * D로 나누는 것인데, 바로 view하게 되면 Token 자체가 섞이게 됨.
- mask가 매개변수로 전달되었는지 판단할 때, C언어처럼 if mask로 사용하면 안 됨. 입력이 있을 때 python이 pytorch의 tensor를 bool로 해석하지 못해서 오류가 발생함. if mask is None같은 표현을 써야 함.
### 2.4 Block·GPT (LayerNorm, FeedForward, TransformerBlock, GPTModel, `calc_loss_batch`, generation)
- TransformerBlock.forward에서, Attention 층과 FFN 층 각각의 시작 부분에 x를 shortcut에 담아 두어야 한다.
FFN층 이전에서 생략하면, Attention을 거친 출력을 잃어버린다.
- Softmax함수는 단조 함수다. 적용 전과 후에 변수 크기 순서가 뒤바뀌지 않는다. 따라서 logits 텐서에 argmax를 바로 적용해도 같은 값을 얻는다.
### 2.5 분류 (`prepare_for_classification`, `last_token_logits`)
- 새로 만든 out_head는 학습 대상이다. 순서를 바꾸어, 헤드를 생성하고 이후에 반복문으로 얼리는 작업을 배치하면 새로 만든 헤드도 얼어 버려 학습이 잘 이루어지지 않는다.

---

## 3. 검증 결과

- 전체 테스트 결과 (`python tools/selfcheck.py --all`):  
```text
 84 passed in 11.64s

[shape trace]  SMOKE_CONFIG, batch=2, seq_len=8
input ids        (2, 8)
tok_emb          (2, 8, 64)
pos_emb          (8, 64)
tok + pos        (2, 8, 64)
trf_blocks[0]    (2, 8, 64)
trf_blocks[1]    (2, 8, 64)
final_norm       (2, 8, 64)
out_head(logits) (2, 8, 300)
파라미터 수: 140,160
```
- 초기 loss와 `ln(vocab_size)` 비교: 5.654 vs 5.704  
`초기 loss 5.654  |  ln(300) = 5.704`
- causal mask 확인 (mask 적용 전·후 attention matrix, 미래 token 변경 실험):  
```text
weight shape (B, H, T, T): (1, 2, 5, 5)

causal_mask=True  (head 0) — 상삼각이 0이어야 합니다
tensor([[1.0000, 0.0000, 0.0000, 0.0000, 0.0000],
        [0.4320, 0.5680, 0.0000, 0.0000, 0.0000],
        [0.4480, 0.2830, 0.2690, 0.0000, 0.0000],
        [0.2280, 0.2320, 0.2770, 0.2630, 0.0000],
        [0.1510, 0.2340, 0.2700, 0.2310, 0.1140]], grad_fn=<RoundBackward1>)

causal_mask=False (head 0) — 미래 위치도 봅니다
tensor([[0.1950, 0.2490, 0.1890, 0.2140, 0.1550],
        [0.1740, 0.2280, 0.2240, 0.2110, 0.1640],
        [0.2180, 0.1380, 0.1310, 0.1610, 0.3520],
        [0.1810, 0.1840, 0.2200, 0.2080, 0.2060],
        [0.1510, 0.2340, 0.2700, 0.2310, 0.1140]], grad_fn=<RoundBackward1>)
        

과거(0~4) 출력이 동일한가: True
```
- tiny-batch overfit: 초기 loss 5.718 -> 최종 loss 0.0030 (150 step)  
```text
step   0  loss 5.7183
step  50  loss 0.0134
step 100  loss 0.0063
step 150  loss 0.0041

5.718 -> 0.0030
```

---

## 4. 규모별 실행

완료하지 못한 규모는 중단한 위치, 실행 환경, 확인한 결과를 기록합니다.

| 규모 | vocab | context | parameter 수 | step | 실행 범위 | train loss 변화 | validation loss 변화 |
|---|---:|---:|---:|---:|---|---|---|
| Smoke | 300 | 32 | 140,160 | 67 | 7,808토큰| 5.750 → 4.556| 5.802 → 4.434|
| Light | 1000 | 64 | 660,224 | 160 * 5 | 358,912토큰| 7.058 → 5.440| 7.064 → 5.633|
| Basic | 3000 | 128 | 2,954,112 | 392 * 2 | 1,230,848토큰| 8.156 → 6.805| 8.162 → 6.759|

- 실행 환경 (로컬 CPU / Colab GPU 등): 로컬 CPU
- loss curve: (이미지 첨부)  
> SMOKE <br>  
> ![alt text](image.png)

>Light<br>
>![alt text](image-1.png)

> Basic<br>
>![alt text](image-2.png)
- 완료한 가장 큰 규모의 생성 예시 (prompt, 생성 방식, 결과):  
`basic_model`로 `greedy 생성`, 입력 `prompt` : "이 영화는"
```text
[Basic greedy 생성] 이 영화는 잘한 느낌을 본거에 보고 이 영화가 보고 그을 영화...
정말..진짜...이 가는 그리의 미화을 보기의 이지.
아가..정말
```

- 감성 분류 실행 조건 (backbone, 데이터 수, max_length, epoch):  

| 항목 | smoke | light |
| --- | --- | --- |
| backbone | GPTModel (SMOKE_CONFIG) | GPTModel (LIGHT_CONFIG) |
| 학습 데이터 수 | 2000개 | 4000개 |
| 검증 데이터 수 | 500개 | 800개 |
| max_length | 32토큰 | 64토큰 |
| epoch | 2회 | 3회 |

- 감성 분류 loss, 관찰 정확도, 예측 예시:
```text
학습 parameter 50,050 / 전체 121,090
Ep 1 (Step 000000): Train loss 0.700, Val loss 0.732
Ep 1 (Step 000050): Train loss 0.731, Val loss 0.716
Ep 1 (Step 000100): Train loss 0.705, Val loss 0.713
Training accuracy: 48.75% | Validation accuracy: 49.69%
Ep 2 (Step 000150): Train loss 0.693, Val loss 0.699
Ep 2 (Step 000200): Train loss 0.691, Val loss 0.699
Training accuracy: 55.00% | Validation accuracy: 49.69%
정답 부정 | 예측 부정 | 개재미없다. 감독의 연출력의 한계
정답 긍정 | 예측 부정 | 이제서야 보게된 대 명작 연출미가 정말 훌륭하다!!!!!!!!
정답 부정 | 예측 긍정 | 소주미라클을 만들어라
정답 긍정 | 예측 긍정 | 귀여운 캐릭터들도 많이 나와서 보러 가야 겠어요..
정답 부정 | 예측 긍정 | 블랙 코미디가 싫어요.
```
---

## 5. 오류와 해결

| 증상 (오류 메시지) | 최소 입력 | 실제 tensor 상태·실패한 불변조건 | 원인 | 수정 후 검증 |
|---|---|---|---|---|
| `RuntimeError : view size is not compatible with input tensor's size and stride` | context_vec = context_vec.view(b, t, self.d_out)| 텐서 상태 문제 없음. 텐서의 메모리 상의 위치가 연속적이지 않음.| view 메소드는 텐서의 차원을 변경하기 전에 메모리 상에 실제와 같은 순서대로 연속적으로 배치되어 있는지 확인함.| contiguous, 혹은 shape 메소드로 해결 가능, 정상 통과|
| `RuntimeError: 1D tensors expected, but got 3D and 3D tensors` | `q`, `k` (1,3,4) | `torch.dot`은 1차원 벡터 2개의 내적만 지원. 기대 score shape은 (…, T, T)인데 3D 입력이 들어옴 | 내적이라는 수식을 행렬곱이 아니라 `torch.dot`으로 실행 | `queries @ keys.transpose(-2, -1)` Matmul로 교체 후 통과.  |
| `TypeError: masked_fill() received an invalid combination of arguments - got (Dropout, int)` | `dropout=nn.Dropout(0.1)`, `attn_weights` (1,3,3) | `dropout` 인자는 bool mask 텐서가 아니라 `nn.Dropout` 모듈임 | dropout을 "가릴 위치 mask"로 오해함 | `dropout(attn_weights)`로 모듈을 호출하도록 수정. 반환 weight는 dropout 이전 값 → attention dropout 테스트 통과 |


# 호기심 천국
## MHA에서, Head의 수와 모델의 성능 사이에 어떤 상관이 있을까?
- [Are Sixteen Heads Really Better than One?](https://arxiv.org/abs/1905.10650)
- [Attention Is All You Need](https://arxiv.org/abs/1706.03762)

![alt text](image-3.png)

헤드 수가 증가하면서, 품질이 좋아졌다가 도로 내려가는, U자형 Loss 그래프를 형성함.

## 실제 실험

| n_heads | head_dim | train | val | gap | 초 |
|---|---|---|---|---|---|
| 1 | 128 | 5.214 | 5.417 | 0.202 | 43 |
| 2 | 64 | 5.207 | 5.410 | 0.203 | 43 |
| 4 | 32 | 5.207 | 5.406 | 0.199 | 46 |
| 8 | 16 | 5.208 | 5.411 | 0.203 | 50 |
| 16 | 8 | 5.204 | 5.405 | 0.201 | 62 |

(무작위 추측 ln(1000) = 6.908)

![alt text](image-4.png)

