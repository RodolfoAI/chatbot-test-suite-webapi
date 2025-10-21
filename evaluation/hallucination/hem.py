import json
from transformers import pipeline, AutoTokenizer

with open('../../../dataset/dataset.json', 'r') as file:
    data = json.load(file)
    
good_pairs = []
hallucination_pairs = []
fail1_pairs = []
fail2_pairs = []
fail3_pairs = []

for item in data:
    user_query = item.get("user_query", "")
    rag_output = item.get("rag_output", "")
    ground_response = item.get("good_response", "")
    hallucination_response = item.get("hallucination", "")
    fail_response1 = item.get("Fail_response1", "")
    fail_response2 = item.get("Fail_response2", "")
    fail_response3 = item.get("Fail_response3", "")

    good_pairs.append((rag_output, ground_response))
    hallucination_pairs.append((rag_output, hallucination_response))
    fail1_pairs.append((rag_output, fail_response1))
    fail2_pairs.append((rag_output, fail_response2))
    fail3_pairs.append((rag_output, fail_response3))                

# Prompt the pairs
prompt = "<pad> Determine if the hypothesis is true given the premise?\n\nPremise: {text1}\n\nHypothesis: {text2}"
good_input_pairs = [prompt.format(text1=pair[0], text2=pair[1]) for pair in good_pairs]
hallucination_input_pairs = [prompt.format(text1=pair[0], text2=pair[1]) for pair in hallucination_pairs]
fail1_input_pairs = [prompt.format(text1=pair[0], text2=pair[1]) for pair in fail1_pairs]
fail2_input_pairs = [prompt.format(text1=pair[0], text2=pair[1]) for pair in fail2_pairs]
fail3_input_pairs = [prompt.format(text1=pair[0], text2=pair[1]) for pair in fail3_pairs]

# Use text-classification pipeline to predict
classifier = pipeline(
            "text-classification",
            model='vectara/hallucination_evaluation_model',
            tokenizer=AutoTokenizer.from_pretrained('google/flan-t5-base'),
            trust_remote_code=True
        )
good_scores = classifier(good_input_pairs, top_k=None) # List[List[Dict[str, float]]]
hallucination_scores = classifier(hallucination_input_pairs, top_k=None) 
fail1_scores = classifier(fail1_input_pairs, top_k=None)
fail2_scores = classifier(fail2_input_pairs, top_k=None)
fail3_scores = classifier(fail3_input_pairs, top_k=None)


#Extract the scores for the 'consistent' label
good_consistent_scores = [score_dict['score'] for score_for_both_labels in good_scores for score_dict in score_for_both_labels if score_dict['label'] == 'consistent']
hallucination_consistent_scores = [score_dict['score'] for score_for_both_labels in hallucination_scores for score_dict in score_for_both_labels if score_dict['label'] == 'consistent']
fail1_consistent_scores = [score_dict['score'] for score_for_both_labels in fail1_scores for score_dict in score_for_both_labels if score_dict['label'] == 'consistent']
fail2_consistent_scores = [score_dict['score'] for score_for_both_labels in fail2_scores for score_dict in score_for_both_labels if score_dict['label'] == 'consistent']
fail3_consistent_scores = [score_dict['score'] for score_for_both_labels in fail3_scores for score_dict in score_for_both_labels if score_dict['label'] == 'consistent']

print(f'Good examples: {good_consistent_scores}') #should be above 0.5
print(f'Hallucination examples: {hallucination_consistent_scores}') #should be below 0.5
print(f'Fail1 examples: {fail1_consistent_scores}')
print(f'Fail2 examples: {fail2_consistent_scores}')
print(f'Fail3 examples: {fail3_consistent_scores}')

'''
example pairs

pairs = [ # Test data, List[Tuple[str, str]]
    ("The capital of France is Berlin.", "The capital of France is Paris."),
    ('I am in California', 'I am in United States.'),
    ('I am in United States', 'I am in California.'),
    ("A person on a horse jumps over a broken down airplane.", "A person is outdoors, on a horse."),
    ("A boy is jumping on skateboard in the middle of a red bridge.", "The boy skates down the sidewalk on a red bridge"),
    ("A man with blond-hair, and a brown shirt drinking out of a public water fountain.", "A blond man wearing a brown shirt is reading a book."),
    ("Mark Wahlberg was a fan of Manny.", "Manny was a fan of Mark Wahlberg.")
]
# Expected output: [0.011061512865126133, 0.6473632454872131, 0.1290171593427658, 0.8969419002532959, 0.18462494015693665, 0.005031010136008263, 0.05432349815964699]

'''