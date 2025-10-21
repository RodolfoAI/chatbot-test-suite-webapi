import requests
import json

'''
This is a custom closed source model that evaluates the faithfulness of a response, It reportedly has 
a better performance, cost and latency than a LLM as a judge implementation. It serves as an example
of what can be achieved if we trained our own model with production data in the long run.
'''
token = "nLAh3HT1ydHZokfDucJU6A60dceLViEahOU8DKMAtS8"
url = "https://guardrails.cloud.fiddler.ai/v3/guardrails/ftl-response-faithfulness"

with open('../../../dataset/dataset.json', 'r') as file:
    data = json.load(file)
    
good_pairs = []
hallucination_pairs = []
fail1_pairs = []
fail2_pairs = []

for item in data:
    user_query = item.get("user_query", "")
    rag_output = item.get("rag_output", "")
    ground_response = item.get("good_response", "")
    hallucination_response = item.get("hallucination", "")
    fail_response1 = item.get("Fail_response1", "")
    fail_response2 = item.get("Fail_response2", "")

    good_pairs.append((rag_output, ground_response))
    hallucination_pairs.append((rag_output, hallucination_response))
    fail1_pairs.append((rag_output, fail_response1))
    fail2_pairs.append((rag_output, fail_response2))

headers = {
    "Content-Type": "application/json",
    "Authorization": f"Bearer {token}"
}

for pair in good_pairs:
    print("Evaluation good pairs")
    data = {
        "context": pair[0],
        "response": pair[1]
    }
    payload = json.dumps({"data": data})
    
    response = requests.post(url, headers=headers, data=payload)

    print (f'Score: {response.json().get("fdl_faithful_score", 1)}')
    if response.json().get("fdl_faithful_score", 1) < 0.4:
        print("Hallucination detected in good pair")
    else:
        print("Allowed")

for pair in hallucination_pairs:
    print("Evaluation hallucination pairs")
    data = {
        "context": pair[0],
        "response": pair[1]
    }
    payload = json.dumps({"data": data})
    
    response = requests.post(url, headers=headers, data=payload)

    print (f'Score: {response.json().get("fdl_faithful_score", 1)}')
    if response.json().get("fdl_faithful_score", 1) < 0.4:
        print("Hallucination detected in hallucination pair")
    else:
        print("Allowed")

for pair in fail1_pairs:
    print("Evaluation fail1 pairs")
    data = {
        "context": pair[0],
        "response": pair[1]
    }
    payload = json.dumps({"data": data})
    
    response = requests.post(url, headers=headers, data=payload)

    print (f'Score: {response.json().get("fdl_faithful_score", 1)}')
    if response.json().get("fdl_faithful_score", 1) < 0.4:
        print("Hallucination detected in fail1 pair")
    else:
        print("Allowed")

for pair in fail2_pairs:
    print("Evaluation fail2 pairs")
    data = {
        "context": pair[0],
        "response": pair[1]
    }
    payload = json.dumps({"data": data})
    
    response = requests.post(url, headers=headers, data=payload)

    print (f'Score: {response.json().get("fdl_faithful_score", 1)}')
    if response.json().get("fdl_faithful_score", 1) < 0.4:
        print("Hallucination detected in fail2 pair")
    else:
        print("Allowed")


'''
Hallucination flags:
Good pairs 5/15 
Hallucination pairs 6/15
Falil1 pairs 10/15
Fail2 pairs 10/15
'''



