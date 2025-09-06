import torch
import ollama
from flask import Flask, request, jsonify
import csv


def open_file(filepath):
    content = []
    with open(filepath, 'r', encoding='utf-8') as csv_file:
        reader = csv.reader(csv_file)
        for row in reader:
            content.append(', '.join(row))
    return content


def generate_embeddings(texts, model_name):
    embeddings = []
    for text in texts:
        response = ollama.embeddings(model=model_name, prompt=text)
        embeddings.append(response["embedding"])
    return torch.tensor(embeddings)


def get_relevant_context(vault_content, embeddings, keywords, model_name, top_k=3):
    if embeddings.nelement() == 0:
        return []

    input_embedding = ollama.embeddings(model=model_name, prompt=keywords)["embedding"]
    input_embedding_tensor = torch.tensor(input_embedding).unsqueeze(0)

    cos_scores = torch.cosine_similarity(input_embedding_tensor, embeddings)
    top_k = min(top_k, len(cos_scores))
    top_indices = torch.topk(cos_scores, k=top_k)[1].tolist()

    relevant_context = [vault_content[idx].strip() for idx in top_indices]

    return relevant_context


def ollama_chat(messages, model_name):
    response = ollama.chat(model=model_name, messages=messages)
    return response['message']['content']


app = Flask(__name__)

context_model = "mxbai-embed-large"
main_model = "llama3.1"
file_name = "context.csv"
file_content = open_file(file_name)
file_embeddings = generate_embeddings(file_content, context_model)


@app.route('/query', methods=['POST'])
def query():
    data = request.json
    user_input = data.get('query')
    history = data.get('history', [])

    if not user_input:
        return jsonify({"error": "Invalid request."}), 400

    print("User input: " + user_input)
    print("History: " + ",".join(history))

    keywords = ollama_chat(history + [
        {"role": "system", "content": f"You are a keyword extraction assistant. Your task is to extract product names and product parameters from user questions. "
                                      f"For each user input, you should only return a comma-separated list of the most relevant product keywords (product name, parameters). "
                                      f"Provide the keywords in the format: 'product_name, parameter1, parameter2'. "
                                      f"Examples:\n"
                                      f"Example 1: User question: 'I'm looking for a Samsung phone.' "
                                      f"Response: 'Samsung, Phone'.\n"
                                      f"Example 2: User question: 'How much RAM does the Samsung phone have?' History: (user: 'I'm looking for a Samsung phone.' response: 'Samsung, Phone') "
                                      f"Response: 'Samsung, Phone, RAM'.\n"
                                      f"Now, based on the current user input, extract the keywords:"},
        {"role": "user", "content": user_input}
    ], main_model)
    print("Keywords: " + keywords)

    relevant_context = get_relevant_context(file_content, file_embeddings, keywords, context_model)
    print("Relevant context: " + "\n".join(relevant_context))

    response = ollama_chat([
        {"role": "system", "content": f"You are a helpful assistant in an online shop. "
                                      f"Your task is to assist the user in choosing the best product based on their query and the provided context. "
                                      f"Use the context to generate a detailed and helpful response. "
                                      f"Answer only related to the product selection and its parameters; do not provide any unrelated information. "
                                      f"Translate the response to the user's language based on the input query. "
                                      f"Context: \"{relevant_context}\""}
    ] + history + [
        {"role": "user", "content": user_input}
    ], main_model)
    print("Response: " + response)

    products = ollama_chat([
        {"role": "system", "content": f"You are a product identifier. Your task is to extract only the product IDs from the answer provided to the user. "
                                      f"Search through the given product data and match the relevant product IDs based on the response. "
                                      f"Return only the IDs of the products that were mentioned in the answer, separated by commas."
                                      f"Do not provide any other text or descriptions."},
        {"role": "user", "content": f"Find the product IDs that match the products mentioned in this response: \"{response}\". "
                                    f"Here is the product data: \"{relevant_context}\". "
                                    f"Example: If the response contains the description 'Below are the parameters of the 1.80 m high gate', "
                                    f"you should return the product ID like '123, 345 ...'."
                                    f"Now, based on the provided response, find and return only the matching product IDs, separated by commas."}
    ], main_model)
    print("Products used: " + products)

    return jsonify({"response": response, "products": products})


@app.route('/check', methods=['POST'])
def check():
    data = request.json
    user_input = data.get('query')

    if not user_input:
        return jsonify({"error": "Invalid request."}), 400

    response = ollama_chat([
        {"role": "system", "content": f"What is the user's question about? "
                                      f"Choose one of  these options 'product-information', 'print-pricing', 'embroidery-pricing', 'print-information', 'embroidery-information'. "
                                      f"Example: user_input: Im looking for Samsung smartphone. response: product-information"},
        {"role": "user", "content": user_input}
    ], main_model)
    print("Response: " + response)

    return jsonify({"response": response})


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
