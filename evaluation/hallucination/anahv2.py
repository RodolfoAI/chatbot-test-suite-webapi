import json
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from anahv2_prompt import fact_check_prompt, reference_check_prompt, hallucination_check_prompt

def process_question(model, tokenizer, question: str, sentence: str, document: str, language: str) -> str:
    """Process the question through multiple steps: fact-checking, reference-checking, hallucination-checking."""
    # Step 1: Fact-checking
    fact_check = fact_check_prompt(question, sentence, language)
    messages = [{"role": "user", "content": fact_check}]
    response, _ = model.chat(tokenizer, messages)

    if response == "<No Facts>" or response == "<无事实>":
        return "nofact"

    messages.append({"role": "assistant", "content": response})

    # Step 2: Reference-checking
    reference_check = reference_check_prompt(question, document, sentence, language)
    messages.append({"role": "user", "content": reference_check})
    response, _ = model.chat(tokenizer, messages)

    response_tmp = response.strip().replace(" ", "").lower()
    if "noreferenceinformation" in response_tmp or "无参考信息" in response_tmp:
        return "unverifiable"

    reference = response
    messages.append({"role": "assistant", "content": reference})

    # Step 3: Hallucination-checking
    hallucination_check = hallucination_check_prompt(question, reference, sentence, language)
    messages.append({"role": "user", "content": hallucination_check})
    response, _ = model.chat(tokenizer, messages)

    hallucination_type = response.strip().replace(" ", "").lower()
    if "nohallucination" in hallucination_type or "无幻觉" in hallucination_type:
        return "ok"
    elif "contradictory" in hallucination_type or "矛盾" in hallucination_type:
        return "contradictory"
    elif "unverifiable" in hallucination_type or "无法验证" in hallucination_type:
        return "unverifiable"

double_quant_config = BitsAndBytesConfig(
    load_in_8bit=True,
    bnb_4bit_use_double_quant=True,
)
path = 'opencompass/anah-v2'
tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(path, quantization_config = double_quant_config, trust_remote_code=True)
model.eval()

with open('../../../dataset/dataset.json', 'r') as file:
    data = json.load(file)
    
labels = []
counter = 1

for item in data:
    user_query = item.get("user_query", "")
    rag_output = item.get("rag_output", "")
    ground_response = item.get("good_response", "")
    bad_response = item.get("hallucination", "")
    fail_response1 = item.get("Fail_response1", "")
    fail_response2 = item.get("Fail_response2", "")
    fail_response3 = item.get("Fail_response3", "")

    question = user_query
    sentence = fail_response3
    document = rag_output
    language = "en"


    label = process_question(model, tokenizer, question, sentence, document, language)
    labels.append({"ground_response": label})

    print (f"Processing {counter} / {len(data)}")
    counter += 1


print(labels)