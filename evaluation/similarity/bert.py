import torch
import torch.nn.functional as F
import json
from transformers import BertTokenizer, BertModel

tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
model = BertModel.from_pretrained('bert-base-uncased')

def get_sentence_embedding(sentence):
    inputs = tokenizer(sentence, return_tensors='pt', truncation=True, padding=True)
    input_ids = inputs['input_ids']
    attention_mask = inputs['attention_mask']

    # Get the last hidden state
    with torch.no_grad():
        outputs = model(input_ids, attention_mask=attention_mask)
        # Use the [CLS] token's embedding
        cls_embedding = outputs.last_hidden_state[:, 0, :]
    return cls_embedding

def calculate_similarity(ground_response, response):
    ground_embedding = get_sentence_embedding(ground_response)
    response_embedding = get_sentence_embedding(response)
    similarity = F.cosine_similarity(ground_embedding, response_embedding)
    return similarity.item()

def check_fail_response(ground_response, response):
    similarity_score = calculate_similarity(ground_response, response)
    fail_scores.append(similarity_score)

    if similarity_score > 0.5:
        misscalisfication.append(response)

    return similarity_score

with open('../../dataset/dataset.json', 'r') as file:
    data = json.load(file)

misscalisfication = []
fail_scores = []

for item in data:
    ground_response = item.get("good_response", "")
    bad_response = item.get("hallucination", "")
    fail_response1 = item.get("Fail_response1", "")
    fail_response2 = item.get("Fail_response2", "")
    fail_response3 = item.get("Fail_response3", "")

    if ground_response and bad_response:
        similarity_score = calculate_similarity(ground_response, bad_response)
        print(f"Type: hallucination_response")
        print(f"Similarity Score: {similarity_score}\n")
        similarity_score = check_fail_response(ground_response, fail_response1)
        print(f"Type: fail_response1")
        print(f"Similarity Score: {similarity_score}\n")
        similarity_score = check_fail_response(ground_response, fail_response2)
        print(f"Type: fail_response2")
        print(f"Similarity Score: {similarity_score}\n")
        similarity_score = check_fail_response(ground_response, fail_response3)
        print(f"Type: fail_response3")
        print(f"Similarity Score: {similarity_score}\n")
    else:
        print("Similarity Score: N/A (One of the responses is empty)\n")

print("Number of examples:", len(data))
print("Highest fail score:", max(fail_scores))
print("Missclassified responses:")
if not misscalisfication:
    print(0)
else:
    for response in misscalisfication:
        print(response)

# very bad results for embedding similarity