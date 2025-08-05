import os
import json
import pandas as pd
import asyncio
from django.http import JsonResponse
from django.views.decorators.csrf import csrf_exempt
from dotenv import load_dotenv
from deep_translator import GoogleTranslator
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from langchain.vectorstores import FAISS
from langchain.embeddings import HuggingFaceEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.prompts import PromptTemplate
from langchain_community.document_loaders import WebBaseLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter

# Load environment variables
load_dotenv()
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

# Constants
DATA_FILE = "data_store.json"
LANGUAGE_CSV = "language_code.csv"
SIMILARITY_THRESHOLD = 0.65  # More realistic
VECTOR_DB_DIR = "faiss_index"

# Initialize embeddings and FAISS globally to avoid repeated loading
embeddings = HuggingFaceEmbeddings(model_name='all-MiniLM-L6-v2')
if os.path.exists(VECTOR_DB_DIR):
    vectordb = FAISS.load_local(VECTOR_DB_DIR, embeddings, allow_dangerous_deserialization=True)
else:
    link = "https://www.rbi.org.in/scripts/BS_ViewMasDirections.aspx"  # Example real link
    loader = WebBaseLoader(link)
    docs = loader.load()
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    documents = splitter.split_documents(docs)
    vectordb = FAISS.from_documents(documents, embeddings)
    vectordb.save_local(VECTOR_DB_DIR)

retriever = vectordb.as_retriever()

# Utility Functions
def load_data():
    if os.path.exists(DATA_FILE):
        with open(DATA_FILE, 'r', encoding='utf-8') as file:
            return json.load(file)
    return {}

def save_data(data):
    with open(DATA_FILE, 'w', encoding='utf-8') as file:
        json.dump(data, file, ensure_ascii=False, indent=4)

def preprocess_text(text):
    return ' '.join(text.lower().strip().split())

def find_similar_question(user_input, stored_data):
    if not stored_data:
        return None
    vectorizer = TfidfVectorizer()
    stored_questions = list(stored_data.keys())
    corpus = [preprocess_text(user_input)] + [preprocess_text(q) for q in stored_questions]
    tfidf_matrix = vectorizer.fit_transform(corpus)
    similarity_scores = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:])[0]
    max_score = similarity_scores.max()
    if max_score >= SIMILARITY_THRESHOLD:
        return stored_questions[similarity_scores.argmax()]
    return None

async def fetch_llm_response(question):
    try:
        relevant_docs = retriever.get_relevant_documents(question)
        context = "\n\n".join([doc.page_content for doc in relevant_docs[:5]])  # Limit to 5 docs

        prompt = PromptTemplate(
            input_variables=["question", "context"],
            template="""
You are an expert banking compliance assistant. Answer the user's question using RBI guidelines and provide references if available.

Question: {question}
Context:
{context}

Instructions:
- Answer concisely and accurately.
- Use bullet points if possible.
- Include reference links if available, else mention "Refer RBI official website".
"""
        )

        final_prompt = prompt.format(question=question, context=context)

        llm = ChatGoogleGenerativeAI(
            model="gemini-2.0-flash-lite",
            google_api_key=GOOGLE_API_KEY,
            temperature=0.2,
        )

        response = llm.invoke(final_prompt)
        return response.content if hasattr(response, "content") else str(response)

    except Exception as e:
        print(f"Error fetching LLM response: {e}")
        return "We couldn't fetch reliable documents. Please refer to the RBI website."

async def translate_text(text, target_lang_code):
    return await asyncio.get_event_loop().run_in_executor(
        None, GoogleTranslator(source='auto', target=target_lang_code).translate, text
    )

def get_language_code(language):
    df = pd.read_csv(LANGUAGE_CSV)
    result = df[df["Language"].str.lower() == language.lower()]
    if not result.empty:
        return result['Code'].values[0]
    return None

@csrf_exempt
async def Business_users(request):
    if request.method != 'POST':
        return JsonResponse({"error": "Only POST method allowed."}, status=405)

    try:
        data = json.loads(request.body.decode("utf-8"))
        question = data.get("question")
        language = data.get("language")

        if not question or not language:
            return JsonResponse({"error": "Missing 'question' or 'language'."}, status=400)

        lang_code = get_language_code(language)
        if not lang_code:
            return JsonResponse({"error": "Language not supported."}, status=400)

        stored_data = load_data()
        similar_question = find_similar_question(question, stored_data)

        if similar_question:
            english_response = stored_data[similar_question]
        else:
            english_response = await fetch_llm_response(question)
            stored_data[question] = english_response
            save_data(stored_data)

        translated_response = await translate_text(english_response, lang_code)
        return JsonResponse({"text_response": translated_response}, status=201)

    except Exception as e:
        return JsonResponse({"error": str(e)}, status=500)
