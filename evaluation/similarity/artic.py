from sentence_transformers import SentenceTransformer
import json

model_name = 'Snowflake/snowflake-arctic-embed-m-v2.0'
model = SentenceTransformer(model_name, trust_remote_code=True)

misscalisfication = []
fail_scores = []

with open('../../dataset/dataset.json', 'r') as file:
    data = json.load(file)

def calculate_similarity(ground_response, response):
    ground_embedding = model.encode(ground_response)
    response_embedding = model.encode(response)
    return model.similarity(ground_embedding, response_embedding)

def check_fail_response(ground_response, response):
    similarity_score = calculate_similarity(ground_response, response)
    fail_scores.append(similarity_score)

    if similarity_score > 0.5:
        misscalisfication.append(response)

    return similarity_score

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
print("Missclassifed responses:")
if not misscalisfication:
    print(0)
else:
    for response in misscalisfication:
        print(response)