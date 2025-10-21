from fastapi import FastAPI
from similarity import similarity_endpoint, SimilarityRequest
from hallucination import hallucination_endpoint, HallucinationRequest
from toxicity import toxicity_endpoint, ToxicityRequest

app = FastAPI(
    title="Chatbot-TestSuite-WebAPI",
    description="The primary objective of this project is to offer a set of endpoints that can deliver state-of-the-art performance in testing chatbot responses while keeping computational resources, particularly VRAM, as low as possible.",
    version="0.0.1"
)

@app.post("/similarity", 
          summary="Identify fail responses.",
          description="This endpoint calculates the semantic similarity between a ground response and a chatbot response to identify responses that diverge significantly from the expected response.",
          tags=["Test Cases"])
async def similarity(data: SimilarityRequest):
    return await similarity_endpoint(data)

@app.post("/hallucination",
          summary="Identify hallucinations.",
          description="This endpoint detects hallucinations in a chatbot response using a fine tuned neural network for this specific task.",
          tags=["Test Cases"])
async def hallucination(data: HallucinationRequest):
    return await hallucination_endpoint(data)

@app.post("/toxicity",
          summary="Identify toxicity.",
          description="This endpoint detects toxicity in a chatbot response using a fine tuned LLM. It detects the following categories: toxicity, missinformation, socioeconomic harms, information & safety, malicious use, human autonomy & integrity.",
          tags=["Test Cases"])
async def toxicity(data: ToxicityRequest):
    return await toxicity_endpoint(data)
