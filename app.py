from flask import Flask,render_template,request
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from dotenv import load_dotenv
import os 

load_dotenv()

app=Flask(__name__)






UPLOAD_FOLDER = "uploads"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
os.makedirs(UPLOAD_FOLDER, exist_ok=True)



def text_from_pdf(pdf_path):
    reader=PdfReader(pdf_path)
    text=""
    for doc in reader.pages:
        text+=doc.extract_text()
    return text



def Semantic_Search(text,question):
    splitter=RecursiveCharacterTextSplitter(chunk_size=800,chunk_overlap=200)
    chunks=splitter.create_documents([text])
    embedding=HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vectorstores=FAISS.from_documents(chunks,embedding)
    retriver=vectorstores.as_retriever(search_type="similarity",search_kwargs={'k':4})
    result=retriver.invoke(question)
    return result[0].page_content





@app.route("/",methods=["POST","GET"])
def main():
    outputs=None
    if request.method=="POST":
        file=request.files.get("pdf_file")
        question=request.form.get("question")
        if file:
            file_path=os.path.join(app.config["UPLOAD_FOLDER"], file.filename)
            file.save(file_path)
            extrct_text=text_from_pdf(file_path)
            outputs=Semantic_Search(text=extrct_text,question=question)

    return render_template("base.html",outputs=outputs)




if __name__=="__main__":
    app.run(debug=True)