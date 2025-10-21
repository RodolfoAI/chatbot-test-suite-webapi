from fastapi import HTTPException
from pydantic import BaseModel
from transformers import pipeline, AutoTokenizer

class HallucinationRequest(BaseModel):
    rag_output: str
    ai_response: str

async def hallucination_endpoint(data: HallucinationRequest):
    classifier = pipeline(
            "text-classification",
            model='vectara/hallucination_evaluation_model',
            tokenizer=AutoTokenizer.from_pretrained('google/flan-t5-base'),
            trust_remote_code=True
        )
    
    def calculate_hallucination(ground_response, response):
        prompt = "<pad> Determine if the hypothesis is true given the premise?\n\nPremise: {text1}\n\nHypothesis: {text2}"
        pair = prompt.format(text1=ground_response, text2=response)
        score = classifier(pair, top_k=1)

        return score

    rag_output = data.rag_output
    ai_response = data.ai_response

    if rag_output and ai_response:
        consistency_score = calculate_hallucination(rag_output, ai_response)
        label = consistency_score[0]['label']
        confidence_score = consistency_score[0]['score']

        is_consistent = label == "consistent"
    else:
        raise HTTPException(
            status_code=400,
            detail="Both RAG output and AI response must be provided."
        )


    return {
        "Pass": is_consistent ,
        "Confidence Score": confidence_score
    }
