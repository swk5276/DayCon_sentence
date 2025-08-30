# 필요한 라이브러리 import
import torch, pandas as pd, numpy as np, itertools, random
from tqdm import tqdm  # 진행 상태 시각화용
from torch.utils.data import Dataset, DataLoader  # 데이터 로딩 도구
import torch.nn.functional as F  # loss 함수 등
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup  # Huggingface 모델
from sklearn.metrics import accuracy_score, f1_score  # 평가 지표

# 설정값 정의
MAX_LEN = 240  # 입력 시퀀스 최대 길이
BATCH_SIZE = 4  # 배치 사이즈
EPOCHS = 10  # 전체 학습 epoch 수
ACCUMULATION_STEPS = 4  # 그래디언트 누적 step
NUM_WORKERS = 0  # Windows 환경 호환을 위한 설정
PIN_MEMORY = True  # 성능 향상을 위한 옵션
MODEL_NAME = "klue/roberta-large"  # 사용할 pretrained 모델
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # GPU 사용 여부
ALL_PERMS = list(itertools.permutations(range(4)))  # 문장 4개의 가능한 모든 순서 조합 (24개)
NEG_SAMPLE = 3  # 고정된 negative 샘플 개수

# 데이터 로딩
train_df = pd.read_csv("train.csv")  # 학습 데이터
test_df = pd.read_csv("test.csv")  # 테스트 데이터
submission_df = pd.read_csv("sample_submission.csv")  # 제출 포맷

# 토크나이저 및 모델 로딩
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)  # 토크나이저 초기화
model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2).to(DEVICE)  # 이진 분류 모델 초기화

# 두 순열의 유사도 측정 함수 (같은 위치에 같은 문장이 있을 때 +1)
def permutation_distance(p1, p2):
    return sum([p1[i] == p2[i] for i in range(4)])

# 문장 쌍 생성 함수 (정답과 negative 포함)
def generate_examples(df, is_train=True, neg_per_sample=3):
    data = []
    for _, row in df.iterrows():
        sents = [row[f"sentence_{i}"] for i in range(4)]  # 4개의 문장
        answer = tuple([row[f"answer_{i}"] for i in range(4)])  # 정답 순서
        data.append((sents[answer[0]], " ".join([sents[i] for i in answer[1:]]), 1))  # 정답 sample 추가
        if is_train:
            wrongs = [p for p in ALL_PERMS if p != answer]  # 정답이 아닌 모든 순열
            wrongs.sort(key=lambda p: permutation_distance(p, answer), reverse=True)  # 정답과 가까운 순으로 정렬
            hard_negatives = wrongs[:5]  # 가장 비슷한 10개
            sampled = random.sample(hard_negatives, k=min(neg_per_sample, len(hard_negatives)))  # 그 중 무작위 추출
            for p in sampled:
                data.append((sents[p[0]], " ".join([sents[i] for i in p[1:]]), 0))  # negative sample 추가
    return data

# PyTorch용 Dataset 클래스 정의
class SOPDataset(Dataset):
    def __init__(self, data, tokenizer, max_len):
        self.data = data
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.data)  # 전체 샘플 수 반환

    def __getitem__(self, idx):
        a, b, label = self.data[idx]  # 첫 문장과 나머지 문장들, 라벨
        inputs = self.tokenizer(a, b, return_tensors='pt', padding='max_length', truncation=True, max_length=self.max_len)  # 토큰화
        return {
            'input_ids': inputs['input_ids'].squeeze(0),  # 입력 ID
            'attention_mask': inputs['attention_mask'].squeeze(0),  # 어텐션 마스크
            'label': torch.tensor(label, dtype=torch.long)  # 라벨
        }

# 학습 시작 전에 한 번만 실제 DataLoader 생성
train_data = generate_examples(train_df, is_train=True, neg_per_sample=NEG_SAMPLE)
train_loader = DataLoader(SOPDataset(train_data, tokenizer, MAX_LEN), batch_size=BATCH_SIZE)

# DataLoader를 기반으로 정확한 step 수 계산
steps_per_epoch = len(train_loader) // ACCUMULATION_STEPS
total_steps = steps_per_epoch * EPOCHS

# Optimizer 및 스케줄러 설정
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5)  # AdamW Optimizer

scheduler = get_linear_schedule_with_warmup(
    optimizer, 
    num_warmup_steps=max(1, total_steps // 10),  # warmup step 수
    num_training_steps=total_steps  # 전체 step 수
)

# 라벨 스무딩 손실 함수 정의
def label_smoothing_loss(logits, target, epsilon=0.1):
    n_classes = logits.size(-1)  # 클래스 수
    log_probs = F.log_softmax(logits, dim=-1)  # 로그 소프트맥스
    one_hot = F.one_hot(target, num_classes=n_classes).float()  # 원핫 벡터
    soft_target = (1 - epsilon) * one_hot + epsilon / n_classes  # 스무딩 적용
    return F.kl_div(log_probs, soft_target, reduction='batchmean')  # KL divergence 계산

# 학습 시작
model.train()
best_f1 = 0.0  # 최고 F1 점수 기록용

# 전체 학습 루프
for epoch in range(EPOCHS):
    torch.cuda.empty_cache()
    train_data = generate_examples(train_df, is_train=True, neg_per_sample=NEG_SAMPLE)  # 학습용 데이터 생성
    train_loader = DataLoader(SOPDataset(train_data, tokenizer, MAX_LEN), batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY)  # DataLoader 설정

    total_loss, preds, labels = 0, [], []  # 누적 손실, 예측값, 정답값 초기화

    for step, batch in enumerate(tqdm(train_loader, desc=f"[Epoch {epoch+1}]")):  # 미니배치 단위 학습 루프
        input_ids = batch['input_ids'].to(DEVICE)  # 입력
        attn = batch['attention_mask'].to(DEVICE)  # 마스크
        y = batch['label'].to(DEVICE)  # 정답

        out = model(input_ids=input_ids, attention_mask=attn)  # token_type_ids 제거된 것이 맞음
        loss = label_smoothing_loss(out.logits, y) / ACCUMULATION_STEPS  # 손실 계산 (누적용 나누기)
        loss.backward()  # 역전파

        if (step + 1) % ACCUMULATION_STEPS == 0 or (step + 1) == len(train_loader):  # 누적 단위마다 update
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

        total_loss += loss.item() * ACCUMULATION_STEPS  # 총 손실
        preds += torch.argmax(out.logits, dim=1).detach().cpu().tolist()  # 예측값 저장
        labels += y.cpu().tolist()  # 정답 저장

    acc = accuracy_score(labels, preds)  # 정확도 계산
    f1 = f1_score(labels, preds)  # F1 점수 계산
    print(f"Epoch {epoch+1} - Loss: {total_loss:.4f} | Acc: {acc:.4f} | F1: {f1:.4f}")  # 결과 출력

    if f1 > best_f1:  # 최고 성능 모델 저장
        best_f1 = f1
        torch.save(model.state_dict(), "best_model.pt")
        print(f"[Epoch {epoch+1}] best_model.pt 저장 (F1: {f1:.4f})")

# 추론 모드 전환
model.eval()
model.load_state_dict(torch.load("best_model.pt", map_location=DEVICE))  # 최고 모델 불러오기
all_preds = []  # 최종 예측 결과 저장 리스트

# 테스트셋 예측
for _, row in tqdm(test_df.iterrows(), total=len(test_df), desc="Predicting"):
    sents = [row[f"sentence_{i}"] for i in range(4)]  # 테스트 문장들
    a_list, b_list = [], []  # 입력 쌍들 저장용
    for p in ALL_PERMS:
        a_list.append(sents[p[0]])
        b_list.append(" ".join([sents[i] for i in p[1:]]))
    inputs = tokenizer(a_list, b_list, return_tensors='pt', padding='max_length', truncation=True, max_length=MAX_LEN).to(DEVICE)  # 토크나이즈
    with torch.no_grad():  # 역전파 X
        logits = model(**inputs).logits  # 추론
    scores = logits[:, 1].cpu().tolist()  # 정답일 확률
    best_perm = ALL_PERMS[np.argmax(scores)]  # 가장 높은 확률의 순서 선택
    all_preds.append(best_perm)  # 저장

# 제출 파일 생성
for i in range(4):
    submission_df[f"answer_{i}"] = [p[i] for p in all_preds]  # 각 열에 순서 삽입
submission_df.to_csv("submission.csv", index=False)  # 제출 파일 저장
print("submission.csv 저장 완료")  # 완료 출력
