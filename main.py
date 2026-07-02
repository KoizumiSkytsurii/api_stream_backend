import os
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from openai import OpenAI
from pydantic import BaseModel

app = FastAPI(title="AI Fullstack Backend")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# 初始化 OpenAI 客户端，但指向 DeepSeek 的服务器
client = OpenAI(
    api_key=os.getenv("DEEPSEEK_API_KEY"),
    base_url="https://api.deepseek.com"
)

class ChatRequest(BaseModel):
    message: str

@app.post("/api/chat")
async def chat_endpoint(request: ChatRequest):
    
    # 异步生成器：逐块读取 DeepSeek 返回的数据流
    def generate_stream():
        response = client.chat.completions.create(
            model="deepseek-v4-flash", # 日常开发用 flash 速度极快且极便宜；硬核推理可用 deepseek-v4-pro
            messages=[
                {"role": "system", "content": "你是一个精通全栈开发的 AI 助手。"},
                {"role": "user", "content": request.message}
            ],
            stream=True  # 开启流式传输
        )
        
        for chunk in response:
            # 提取文字片段
            content = chunk.choices[0].delta.content
            if content:
                yield content

    # 返回 StreamingResponse，前端就可以像流媒体一样逐步接收
    return StreamingResponse(generate_stream(), media_type="text/plain")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)