from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, field_validator
from model import load_model
from predict import predict_text

resources = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    model, tokenizer, device = load_model()
    resources['model'] = model
    resources['tokenizer'] = tokenizer
    resources['device'] = device
    yield
    resources.clear()


app = FastAPI(title='情感分析', lifespan=lifespan)


class ReviewRequest(BaseModel):
    text: str

    @field_validator('text')
    @classmethod
    def text_must_not_be_empty(cls, v):
        if not v.strip():
            raise ValueError('文本不能为空')
        if len(v) > 512:
            raise ValueError('文本长度不能超过512个字符')
        return v.strip()


class ReviewResponse(BaseModel):
    category: str
    confidence: float


@app.get('/health')
def health():
    return {"status": "OK", "model_loaded": "model" in resources}


@app.post('/predict', response_model=ReviewResponse)
def predict(request: ReviewRequest):
    try:
        category, prob = predict_text(
            request.text,
            model=resources['model'],
            tokenizer=resources['tokenizer'],
            device=resources['device']
        )

        return ReviewResponse(category=category, confidence=round(prob, 2))

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"预测失败：{str(e)}")
