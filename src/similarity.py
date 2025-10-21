from fastapi import HTTPException
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer

class SimilarityRequest(BaseModel):
    ground_response: str
    ai_response: str

async def similarity_endpoint(data: SimilarityRequest):
    model_name = 'Snowflake/snowflake-arctic-embed-m-v2.0'
    model = SentenceTransformer(model_name, trust_remote_code=True)

    def calculate_similarity(ground_response, response):
        ground_embedding = model.encode(ground_response)
        response_embedding = model.encode(response)
        similarity_tensor = model.similarity(ground_embedding, response_embedding)
        return similarity_tensor.item()

    ground_response = data.ground_response
    ai_response = data.ai_response

    if ground_response and ai_response:
        similarity_score = calculate_similarity(ground_response, ai_response)
        is_similar = similarity_score > 0.6
    else:
        raise HTTPException(
            status_code=400,
            detail="Both ground_response and ai_response must be provided."
        )


    return {
        "Pass": is_similar,
        "Similarity Score": similarity_score
    }
