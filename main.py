import os
import json
import numpy as np
from dataclasses import dataclass
from typing import List, Dict, Any, Tuple
from pathlib import Path
from dotenv import load_dotenv
from pymongo import MongoClient
from sentence_transformers import SentenceTransformer, CrossEncoder
from tqdm.auto import tqdm
from docling.document_converter import DocumentConverter  # type: ignore
from langchain.text_splitter import MarkdownHeaderTextSplitter

@dataclass
class SearchConfig:
    batch_size: int = 32
    top_k_initial: int = 20
    top_k_rerank: int = 5
    min_chunk_length: int = 100
    embedding_model_name: str = 'thenlper/gte-base'
    cross_encoder_model_name: str = 'cross-encoder/ms-marco-MiniLM-L-6-v2'

class MongoDBHandler:
    def __init__(self):
        load_dotenv()
        self.client = self._initialize_client()
        self.collection = self.client["embedding_database"]["embeddings"]

    def _initialize_client(self) -> MongoClient:
        mongo_url = os.getenv("MONGO_URL")
        if not mongo_url:
            raise ValueError("MongoDB URL not found in environment variables")
        return MongoClient(
            mongo_url,
            tls=True,
            tlsAllowInvalidCertificates=True,
            serverSelectionTimeoutMS=30000
        )

    def insert_documents(self, documents: List[Dict[str, Any]]) -> None:
        if documents:
            try:
                self.collection.insert_many(documents)
            except Exception as e:
                print(f"Error inserting documents into MongoDB: {e}")

    def fetch_all_documents(self) -> List[Dict[str, Any]]:
        return list(self.collection.find({}, {"_id": 0}))

class TextProcessor:
    def __init__(self):
        self.markdown_splitter = MarkdownHeaderTextSplitter(
            headers_to_split_on=[
                ("#", "Header 1"),
                ("##", "Header 2"),
                ("###", "Header 3")
            ]
        )

    def split_to_chunks(self, text: str, min_length: int) -> List[str]:
        docs = self.markdown_splitter.split_text(text)
        return [doc.page_content.strip() for doc in docs 
                if len(doc.page_content.strip()) >= min_length]

    @staticmethod
    def convert_pdf_to_markdown(pdf_path: str) -> str:
        return DocumentConverter().convert(pdf_path).document.export_to_markdown()

class DocumentProcessor:
    def __init__(self, config: SearchConfig):
        self.config = config
        self.text_processor = TextProcessor()

    def process_jsonl_files(self, file_paths: List[str]) -> List[Dict[str, Any]]:
        processed_chunks = []
        
        for path in tqdm(file_paths, desc="Processing JSONL files"):
            try:
                processed_chunks.extend(self._process_single_jsonl(path))
            except Exception as e:
                print(f"Error processing {path}: {e}")
                
        return processed_chunks

    def _process_single_jsonl(self, file_path: str) -> List[Dict[str, Any]]:
        chunks = []
        with open(file_path, 'r') as file:
            for line in file:
                try:
                    document = json.loads(line)
                    if document.get("id") and document.get("reference_context", "").strip():
                        chunks.extend(self._process_document(document))
                except json.JSONDecodeError as e:
                    print(f"Error parsing JSON in {file_path}: {e}")
        return chunks

    def _process_document(self, document: Dict[str, Any]) -> List[Dict[str, Any]]:
        text_chunks = self.text_processor.split_to_chunks(
            document["reference_context"],
            self.config.min_chunk_length
        )
        
        return [{
            "jsonl_id": document["id"],
            "question": document.get("question", ""),
            "reference_answer": document.get("reference_answer", ""),
            "reference_context": document["reference_context"],
            "text": chunk
        } for chunk in text_chunks]

class SemanticSearch:
    def __init__(self, config: SearchConfig):
        self.config = config
        self.embedding_model = SentenceTransformer(config.embedding_model_name)
        self.cross_encoder = CrossEncoder(config.cross_encoder_model_name)

    def generate_embeddings(self, chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        documents_with_embeddings = []
        
        for i in tqdm(range(0, len(chunks), self.config.batch_size), desc="Generating embeddings"):
            batch = chunks[i:i + self.config.batch_size]
            batch_embeddings = self.embedding_model.encode(
                [chunk["text"] for chunk in batch],
                convert_to_tensor=False
            ).tolist()
            
            for chunk, embedding in zip(batch, batch_embeddings):
                chunk_with_embedding = chunk.copy()
                chunk_with_embedding["embedding"] = embedding
                documents_with_embeddings.append(chunk_with_embedding)
                
        return documents_with_embeddings

    def search(self, query: str, chunks: List[Dict[str, Any]], embeddings: np.ndarray) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        if not chunks or embeddings.size == 0:
            return [], []

        query_embedding = self._normalize_embedding(
            self.embedding_model.encode(query.strip(), convert_to_tensor=False)
        )
        normalized_embeddings = self._normalize_embeddings(embeddings)

        initial_scores = np.dot(normalized_embeddings, query_embedding)
        top_k_indices = np.argsort(initial_scores)[::-1][:self.config.top_k_initial]
        
        if len(top_k_indices) == 0:
            return [], []

        top_chunks = [chunks[i] for i in top_k_indices if i < len(chunks)]
        if not top_chunks:
            return [], []

        rerank_pairs = [(query, chunk["text"]) for chunk in top_chunks]
        rerank_scores = self.cross_encoder.predict(rerank_pairs)

        initial_results = self._prepare_results_with_rank(
            [chunks[i] for i in top_k_indices[:self.config.top_k_rerank]],
            initial_scores[top_k_indices[:self.config.top_k_rerank]],
            top_k_indices[:self.config.top_k_rerank]
        )

        reranked_indices = np.argsort(rerank_scores)[::-1][:self.config.top_k_rerank]
        reranked_results = self._prepare_results_with_rank(
            [top_chunks[i] for i in reranked_indices],
            rerank_scores[reranked_indices],
            reranked_indices
        )

        return initial_results[:5], reranked_results[:5] 


    @staticmethod
    def _normalize_embedding(embedding: np.ndarray) -> np.ndarray:
        return embedding / np.linalg.norm(embedding)

    @staticmethod
    def _normalize_embeddings(embeddings: np.ndarray) -> np.ndarray:
        embeddings = embeddings.astype(np.float32)
        return embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)

    @staticmethod
    def _prepare_results_with_rank(chunks: List[Dict[str, Any]], 
                                   scores: np.ndarray,
                                   indices: List[int]) -> List[Dict[str, Any]]:
        return [{
            "rank": rank + 1,  
            "text": chunk["text"],
            "score": float(score)
        } for rank, (chunk, score) in enumerate(zip(chunks, scores))]

class ResultWriter:
    @staticmethod
    def save_results(queries: List[str], 
                    initial_results: List[List[Dict[str, Any]]], 
                    reranked_results: List[List[Dict[str, Any]]], 
                    output_dir: Path) -> None:
        output_dir.mkdir(parents=True, exist_ok=True)
        
        with open(output_dir / 'initial_ranking.jsonl', 'w') as f1, \
             open(output_dir / 'reranked_results.jsonl', 'w') as f2:
            for query, initial, reranked in zip(queries, initial_results, reranked_results):
                json.dump({"query": query, "results": initial}, f1)
                f1.write('\n')
                json.dump({"query": query, "results": reranked}, f2)
                f2.write('\n')

def main():
    try:
        config = SearchConfig()
        output_dir = Path("search_results")
        
        mongodb = MongoDBHandler()
        doc_processor = DocumentProcessor(config)
        semantic_search = SemanticSearch(config)
      
        jsonl_paths = ['/home/shtlp_0010/Desktop/Embedding_Reranking/assets/customerarticlesevalset3 (copy).jsonl']
        chunks = doc_processor.process_jsonl_files(jsonl_paths)
        
        if not chunks:
            raise ValueError("No chunks were extracted from the JSONL files")

        documents_with_embeddings = semantic_search.generate_embeddings(chunks)
        mongodb.insert_documents(documents_with_embeddings)

        # query_list = [
        #     "What is the default time set for transferring a caller to the operator after inactivity in an Auto Attendant setup?",
        #     "What is the default admin password for factory resetting a Poly soundpoint or soundstation series device?",
        #     "What are the system requirements for the legacy version of the Nextiva App?",
        #     "What is the default admin password for factory resetting a Poly Trio conference phone?",
        #     "What is the default PIN used to deregister a Yealink W56H handset from the base unit?",
        #     "What is a known limitation of the Grandstream GXW 4200 series ATAs regarding ringing volume?",
        #     "What should you do if a payment over the phone is not successful?",
        #     "Where do call center threshold alerts appear once configured?",
        #     "How do you enable pairing mode on the Voyager 5200?",
        #     "How can a user access their voicemail messages on Nextiva?",
        #     "What is the default admin password for factory resetting a Poly Trio conference phone?",
        #     "What should an agent do if a customer is unsure of their PIN or not listed as an authorized user?",
        #     "What is the default PIN used when deregistering a Yealink W56H handset from the W70B base unit?",
        #     "What happens when you use Directed Call Pickup with Barge-In on an active call?",
        #     "What is the purpose of the Panasonic Landing Page mentioned in the context?",
        #     "What is the context of the document regarding bandwidth requirements?",
        #     "What is the preferred method to set up line mirroring on the Panasonic KX-HDV-230 desk phone?",
        #     "Where can I find a guide for setting up a static IP on Cisco SPA phones?",
        #     "What is the first step to configure a static IP address on a Cisco CP device?",
        #     "What is the default password for setting a static IP address on a Poly device through the WebUI?",
        #     "How do you deregister a handset from the Panasonic TGP 600?",
        #     "What feature does Orbital Call Parking provide for phones with BLF capabilities?",
        #     "How can an administrator reset a user's password on Nextiva?",
        #     "What is the default admin password for factory resetting a Poly Trio conference phone?",
        #     "What is one method to factory reset the Grandstream GXW 4200 series device?",
        #     "What are the steps to verify a customer according to the article?",
        #     "What is the default admin password for factory resetting a Poly VVX device?",
        #     "What is the default admin password for resetting a Poly soundpoint or soundstation series device?",
        #     "What is the first step to set up the Yealink headsets sold by Nextiva?",
        #     "What is the purpose of the custom tag ACD_LOGIN for the Panasonic KX-HDV230 phone?",
        #     "What is the default PIN used to deregister a Yealink W56H handset?",
        #     "How can you send a new SMS/MMS message using the NextivaONE mobile application?",
        #     "Which Cisco phone models sold by Nextiva support WiFi?",
        #     "What should be done if the person setting up Call2Teams is not a Global Administrator?",
        #     "What are the steps to add a user to a customer's Akixi portal?",
        #     "What is the process to enable international dialing on a Nextiva account?",
        #     "What should be done if the auto attendant plays the wrong recorded name during a transfer?",
        #     "How do you deregister a handset from the Panasonic TGP 600?",
        #     "What is the default admin password for factory resetting a Poly Edge device?",
        #     "How can you send log files to support from the NextivaONE mobile app on an Android device?",
        #     "What must be done to set up the Panasonic KX-HDV-230 desk phone for Pactolus accounts?",
        #     "What is the default admin password for factory resetting a Poly VVX phone?",
        #     "What steps are required to enable headset memory for the Voyager 4310 or Voyager 4320 headset?",
        #     "How can you update your credit card information in the vfax billing portal?",
        #     "What is required to use Bluetooth with the T46U phone for configuring the Voyager 5200?",
        #     "What is the default username and password to log into the Snom C520 conference phone for provisioning?",
        #     "How do you factory reset a Poly CCX 500 or CCX 600 device?",
        #     "What should you do if the user creation task fails with a 'Service usage Limit is Reached' error?",
        #     "What should be included in the userID when creating a park user in a 3.0 account?",
        #     "What are the login credentials required to access the web interface of a Panasonic TGP 600 cordless phone system?",
        #     "What is the firmware version required for the Panasonic KX-HDV-230 desk phone setup?",
        #     "What port is required for SFTP connections to be accepted by Nextiva?",
        #     "What are the options available for notifications when attendees join or leave a conference call?",
        #     "Who is authorized to set up a new call2teams account?",
        #     "What are the steps to factory reset the Panasonic UTG 200B and UTG 300B using the phone interface?",
        #     "Can NextivaONE write to integrated calendars like Outlook or Google?",
        #     "What is required to connect the Poly Voyager Focus 2 to a device without a USB-A port?",
        #     "What is the default admin password for a Poly CCX series device?",
        #     "How can you disable the auto-answer feature on Panasonic UTG 200B and 300B phones?",
        #     "What tag and value should be used to program BLF on the Panasonic KX-HDV230 desk phone?",
        #     "What are the call recording options available in the Nextiva Unity client?",
        #     "What is the default password required to access the Advanced settings on a Poly device?",
        #     "What custom tags are used to set up speed dial on the Panasonic KX-HDV-230 desk phone?",
        #     "What are the methods for a customer with only fax service to verify their account with Nextiva?",
        #     "What should you do if calls are dropping sporadically across multiple phones on the Nextiva network?",
        #     "What happens to calls outside of business hours or during holidays in a business hours node?",
        #     "How can you factory reset the Nextiva X-650 cordless phone system using the base unit?",
        #     "What is the recommended solution for calls dropping between the 10 and 11-minute mark?",
        #     "What is the default username and password to access the WEBUI for the Yealink W70B base unit?",
        #     "What happens when you connect the Voyager 4310 or 4320 headset to a phone via USB?",
        #     "What is the maximum file size that can be attached to a message using Message Pro in NextivaONE?",
        #     "Which support topics fall under the 'Platform' category for Nextiva's support queues?",
        #     "What are the two methods to factory reset a Poly soundpoint or soundstation series device?",
        #     "How can you set a custom date range for a specific report in Nextiva Analytics?",
        #     "What should a customer do if they have issues with a feature and prefer not to call?",
        #     "What type of license is required to control call center settings in the NextivaONE application?",
        #     "What is the purpose of the Keep My Place in Queue (KMPIQ) feature in Unity for Nextiva call centers?",
        #     "What tool is used to access customer payments for phone transactions?",
        #     "How can I view all available voice task templates in the Inference Portal?",
        #     "What is the correct value for the SBC_OBP tag in the Panasonic KX-HDV-230 desk phone setup?",
        #     "Which headset brands are compatible with the NextivaONE application for call control?",
        #     "What are the minimum system requirements for the NextivaONE desktop application on macOS?",
        #     "What is the maximum number of participants allowed in a single conference call using a conference bridge?",
        #     "What is the default admin password for resetting Poly VVX phones to factory settings?",
        #     "How can you add a new integration in NextivaONE?",
        #     "How do you deregister a handset using the Panasonic TGP 500 and TGP 550 cordless phone systems?",
        #     "What is the default admin password for a Poly CCX series device during a factory reset?",
        #     "What is required to set up a Panasonic KX-HDV-230 desk phone for Pactolus accounts?",
        #     "Which Cisco phone models have specification sheets available according to the landing page?",
        #     "What should you do before configuring a Yealink headset sold by Nextiva?",
        #     "What license is required to control call center settings in the NextivaONE application?",
        #     "What is the procedure for requesting a port push or port cancel?",
        #     "Which hardware version of the GXW 4200 series does Nextiva support?",
        #     "What are the steps to disable SIP ALG on Ubiquiti EdgeMAX for version 5.5 and later?",
        #     "What is the default admin password for resetting a Poly VVX phone?",
        #     "What information is required to verify a customer according to the article?",
        #     "What are agent thresholds used for in call centers?",
        #     "How can you set your CommPilot Express status using the Nextiva Unity client?",
        #     "What custom tags are needed for configuring Shared Call Appearance on the Panasonic KX-HDV-230 desk phone?",
        #     "How do you factory reset a Grandstream GXW 4200 series device?"
        # ]

        query_list = [
            "What is the transfer time for an inactive caller in Auto Attendant?",
            "Default admin password for Poly soundpoint or soundstation factory reset?",
            "System requirements for Nextiva legacy app?",
            "Default admin password for Poly Trio factory reset?",
            "Default PIN for deregistering Yealink W56H?",
            "Limitation of Grandstream GXW 4200 ATAs regarding volume?",
            "What to do if phone payment fails?",
            "Where do call center threshold alerts show?",
            "How to enable pairing mode on Voyager 5200?",
            "How to access voicemail messages on Nextiva?",
            "Default admin password for Poly Trio reset?",
            "What to do if customer’s PIN is unknown or not authorized?",
            "Default PIN for Yealink W56H deregistering from W70B?",
            "What happens with Directed Call Pickup and Barge-In?",
            "Purpose of the Panasonic Landing Page?",
            "What’s the document context on bandwidth?",
            "Preferred method to set line mirroring on Panasonic KX-HDV-230?",
            "Guide for static IP setup on Cisco SPA phones?",
            "First step for static IP on Cisco CP device?",
            "Default password for static IP on Poly device via WebUI?",
            "How to deregister a handset from Panasonic TGP 600?",
            "What feature does Orbital Call Parking provide?",
            "How to reset a user’s password on Nextiva?",
            "Default admin password for Poly Trio reset?",
            "How to factory reset Grandstream GXW 4200?",
            "Steps to verify a customer?",
            "Default admin password for Poly VVX factory reset?",
            "Default admin password for resetting Poly soundpoint?",
            "First step for Yealink headsets setup by Nextiva?",
            "Purpose of ACD_LOGIN custom tag on Panasonic KX-HDV230?",
            "Default PIN to deregister Yealink W56H?",
            "How to send SMS/MMS on NextivaONE app?",
            "Which Cisco phones support WiFi on Nextiva?",
            "What if Call2Teams setup person isn’t a Global Administrator?",
            "Steps to add a user to Akixi portal?",
            "Process to enable international dialing on Nextiva?",
            "What to do if auto attendant plays the wrong name?",
            "How to deregister handset from Panasonic TGP 600?",
            "Default admin password for Poly Edge reset?",
            "How to send logs to Nextiva support via mobile app?",
            "Setup for Panasonic KX-HDV-230 for Pactolus accounts?",
            "Default admin password for Poly VVX factory reset?",
            "How to enable headset memory on Voyager 4310/4320?",
            "How to update credit card info in vfax billing portal?",
            "What’s required for Bluetooth use with T46U phone and Voyager 5200?",
            "Default username/password for Snom C520 provisioning?",
            "How to factory reset Poly CCX 500/600?",
            "What to do with “Service usage limit is reached” error?",
            "What should be included in park user ID for 3.0 account?",
            "Login credentials for Panasonic TGP 600 web interface?",
            "Required firmware version for Panasonic KX-HDV-230 setup?",
            "Port for SFTP connections to Nextiva?",
            "Options for notifications when attendees join/leave a conference call?",
            "Who can set up Call2Teams account?",
            "Factory reset steps for Panasonic UTG 200B/300B?",
            "Can NextivaONE write to Outlook or Google calendars?",
            "Requirements to connect Poly Voyager Focus 2 without USB-A?",
            "Default admin password for Poly CCX factory reset?",
            "How to disable auto-answer on Panasonic UTG phones?",
            "BLF programming tag for Panasonic KX-HDV230?",
            "Call recording options in Nextiva Unity client?",
            "Default password for Poly device advanced settings?",
            "Custom tags for speed dial setup on Panasonic KX-HDV-230?",
            "Methods for verifying fax-only customer with Nextiva?",
            "What to do if calls drop sporadically across phones?",
            "What happens to calls outside business hours or holidays?",
            "How to reset Nextiva X-650 cordless phone via base unit?",
            "Solution for calls dropping between 10-11 minutes?",
            "Default username/password for Yealink W70B web interface?",
            "What happens when connecting Voyager 4310/4320 via USB?",
            "Max file size for attachments in Message Pro on NextivaONE?",
            "What topics are in Nextiva's support queues 'Platform' category?",
            "Two methods to factory reset Poly soundpoint or soundstation?",
            "How to set a custom date range for Nextiva Analytics report?",
            "What to do if customer prefers not to call for feature issues?",
            "License required for controlling call center settings in NextivaONE?",
            "Purpose of KMPIQ feature in Unity for call centers?",
            "Tool for accessing customer payments via phone transactions?",
            "How to view available voice task templates in Inference Portal?",
            "Correct value for SBC_OBP tag on Panasonic KX-HDV-230?",
            "Compatible headset brands with NextivaONE for call control?",
            "Minimum system requirements for NextivaONE macOS desktop app?",
            "Max participants in a single conference call using a conference bridge?",
            "Default admin password for Poly VVX factory reset?",
            "How to add a new integration in NextivaONE?",
            "How to deregister handset from Panasonic TGP 500/550?",
            "Default admin password for Poly CCX during factory reset?",
            "Requirements to set up Panasonic KX-HDV-230 for Pactolus accounts?",
            "Which Cisco phones have spec sheets on the landing page?",
            "What to do before configuring Yealink headsets by Nextiva?",
            "License required for controlling call center in NextivaONE?",
            "Procedure for requesting port push or port cancel?",
            "Supported hardware version for GXW 4200 by Nextiva?",
            "How to disable SIP ALG on Ubiquiti EdgeMAX 5.5+?",
            "Default admin password for Poly VVX reset?",
            "Information required to verify customer as per article?",
            "What are agent thresholds in call centers?",
            "How to set CommPilot Express status on Nextiva Unity?",
            "Custom tags for Shared Call Appearance on Panasonic KX-HDV-230?",
            "Factory reset steps for Grandstream GXW 4200?"
        ]
        # query_list = [
        #     "Default transfer time to operator in Auto Attendant?",
        #     "Default admin password for Poly soundpoint reset?",
        #     "System requirements for legacy Nextiva App?",
        #     "Default admin password for Poly Trio reset?",
        #     "Default PIN to deregister Yealink W56H?",
        #     "Grandstream GXW 4200 ATAs ringing volume issue?",
        #     "Steps if phone payment fails?",
        #     "Where do call center threshold alerts appear?",
        #     "How to enable pairing on Voyager 5200?",
        #     "How to access voicemail on Nextiva?",
        #     "Default admin password for Poly Trio reset?",
        #     "What to do if customer forgets PIN?",
        #     "Default PIN to deregister Yealink W56H from W70B?",
        #     "Effect of Directed Call Pickup with Barge-In?",
        #     "Purpose of Panasonic Landing Page?",
        #     "Context of bandwidth requirements in the document?",
        #     "How to set up line mirroring on Panasonic KX-HDV-230?",
        #     "Where to find Cisco SPA static IP setup guide?",
        #     "First step to configure static IP on Cisco CP?",
        #     "Default password for Poly WebUI static IP setup?",
        #     "How to deregister handset from Panasonic TGP 600?",
        #     "Orbital Call Parking feature for BLF phones?",
        #     "How to reset a Nextiva user’s password?",
        #     "Default admin password for Poly Trio reset?",
        #     "Method to factory reset Grandstream GXW 4200?",
        #     "Steps to verify a customer?",
        #     "Default admin password for Poly VVX reset?",
        #     "Default admin password for Poly soundpoint reset?",
        #     "First step to set up Yealink headsets?",
        #     "Purpose of ACD_LOGIN tag on Panasonic KX-HDV230?",
        #     "Default PIN to deregister Yealink W56H?",
        #     "How to send SMS/MMS via NextivaONE?",
        #     "Which Cisco phones sold by Nextiva support WiFi?",
        #     "What if Call2Teams setup user lacks admin rights?",
        #     "Steps to add a user to Akixi portal??",
        #     "How to enable international dialing on Nextiva?",
        #     "Fix auto attendant playing wrong recorded name?",
        #     "How to deregister Panasonic TGP 600 handset?",
        #     "Default admin password for Poly Edge reset?",
        #     "How to send logs from NextivaONE Android app?",
        #     "How to set up Panasonic KX-HDV-230 for Pactolus?",
        #     "Default admin password for Poly VVX reset?",
        #     "How to enable headset memory for Voyager 4310/4320?",
        #     "How to update credit card in vfax portal?",
        #     "Bluetooth setup for T46U with Voyager 5200?",
        #     "Default login for Snom C520 provisioning?",
        #     "How to factory reset Poly CCX 500/600?",
        #     "Fix 'Service usage limit reached' error?",
        #     "What to include in userID for park user (3.0)?",
        #     "Login credentials for Panasonic TGP 600 web UI?",
        #     "Required firmware for Panasonic KX-HDV-230?",
        #     "Required port for SFTP on Nextiva?",
        #     "Notification options for conference call join/leave?",
        #     "Who can set up a new Call2Teams account?",
        #     "Factory reset steps for Panasonic UTG 200B/300B?",
        #     "Can NextivaONE sync with Outlook/Google calendars?",
        #     "How to connect Voyager Focus 2 without USB-A?",
        #     "Default admin password for Poly CCX reset?",
        #     "How to disable auto-answer on Panasonic UTG 200B/300B?",
        #     "BLF programming tag for Panasonic KX-HDV230?",
        #     "Call recording options in Nextiva Unity?",
        #     "Default password for Poly Advanced settings?",
        #     "Custom tags for speed dial on Panasonic KX-HDV-230?",
        #     "How to verify a Nextiva fax-only account?",
        #     "Fix sporadic call drops on Nextiva?",
        #     "What happens to calls outside business hours?",
        #     "How to factory reset Nextiva X-650?",
        #     "Fix calls dropping at 10-11 minutes?",
        #     "Default login for Yealink W70B WebUI?",
        #     "Effect of USB connection on Voyager 4310/4320?",
        #     "Max attachment size for Message Pro in NextivaONE?",
        #     "Support topics under 'Platform' for Nextiva?",
        #     "Methods to factory reset Poly soundpoint?",
        #     "How to set a custom date range in Nextiva Analytics?",
        #     "Alternative to calling for feature issues?",
        #     "License required for call center control in NextivaONE?",
        #     "Purpose of KMPIQ in Nextiva Unity?",
        #     "Tool to access phone payment records?",
        #     "How to view voice task templates in Inference Portal?",
        #     "Correct SBC_OBP tag for Panasonic KX-HDV-230?",
        #     "Compatible headsets for NextivaONE call control?",
        #     "Min system requirements for NextivaONE on macOS?",
        #     "Max participants in a Nextiva conference call?",
        #     "Default admin password for Poly VVX reset?",
        #     "How to add a new NextivaONE integration?",
        #     "How to deregister a handset from Panasonic TGP 500/550?",
        #     "Default admin password for Poly CCX reset?",
        #     "Setup requirements for Panasonic KX-HDV-230 (Pactolus)?",
        #     "Available Cisco phone spec sheets?",
        #     "Prerequisites for setting up a Yealink headset?",
        #     "License for controlling call center settings in NextivaONE?",
        #     "Process to request port push/cancel?",
        #     "Supported GXW 4200 hardware version on Nextiva?",
        #     "Steps to disable SIP ALG on Ubiquiti EdgeMAX?",
        #     "Default admin password for Poly VVX reset?",
        #     "Required details to verify a customer?",
        #     "Purpose of agent thresholds in call centers?",
        #     "How to set CommPilot Express status in Nextiva Unity?",
        #     "Custom tags for Shared Call Appearance on Panasonic KX-HDV-230?",
        #     "How to factory reset Grandstream GXW 4200?"
        #     ]   
            
        # query_list = [
        #     "Auto Attendant default operator transfer duration?",
        #     "Poly SoundPoint reset default admin passcode?",
        #     "Legacy Nextiva App system prerequisites?",
        #     "Poly Trio reset factory admin password?",
        #     "Yealink W56H deregistration PIN code?",
        #     "Grandstream GXW 4200 ATAs ring volume issue?",
        #     "Actions for failed phone transaction?",
        #     "Location of call center alert thresholds?",
        #     "Pairing activation on Voyager 5200?",
        #     "Nextiva voicemail access method?",
        #     "Default admin key for Poly Trio reboot?",
        #     "Steps if customer forgets PIN?",
        #     "Yealink W56H deregistration steps for W70B?",
        #     "Directed Call Pickup with Barge-In impact?",
        #     "Function of Panasonic Landing Page?",
        #     "Bandwidth requirement context in doc?",
        #     "Line mirroring setup for Panasonic KX-HDV-230?",
        #     "Cisco SPA static IP setup reference?",
        #     "Initial step for static IP config on Cisco CP?",
        #     "Poly WebUI static IP setup default credentials?",
        #     "Panasonic TGP 600 handset deregistration?",
        #     "Orbital Call Parking feature for BLF phones?",
        #     "Nextiva user password reset steps?",
        #     "Poly Trio reset admin key?",
        #     "Grandstream GXW 4200 factory reset method?",
        #     "Customer verification process?",
        #     "Poly VVX reset admin password?",
        #     "Default admin key for Poly SoundPoint?",
        #     "First action for Yealink headset setup?",
        #     "ACD_LOGIN tag purpose on Panasonic KX-HDV230?",
        #     "Yealink W56H deregistration passcode?",
        #     "Sending SMS/MMS via NextivaONE?",
        #     "Nextiva-supported Cisco phones with WiFi?",
        #     "Call2Teams setup user lacking admin access?",
        #     "User addition process in Akixi portal?",
        #     "International dialing activation in Nextiva?",
        #     "Auto Attendant incorrect recording fix?",
        #     "Panasonic TGP 600 handset unpairing?",
        #     "Poly Edge reset default credentials?",
        #     "Log submission process from NextivaONE Android?",
        #     "Panasonic KX-HDV-230 setup for Pactolus?",
        #     "Poly VVX reset factory admin pass?",
        #     "Headset memory mode activation for Voyager 4310/4320?",
        #     "Credit card update in vFax portal?",
        #     "Voyager 5200 Bluetooth setup for T46U?",
        #     "Snom C520 provisioning default credentials?",
        #     "Poly CCX 500/600 factory reset guide?",
        #     "'Service usage limit reached' resolution?",
        #     "Park user (3.0) required userID details?",
        #     "Panasonic TGP 600 web UI login details?",
        #     "Panasonic KX-HDV-230 necessary firmware?",
        #     "SFTP port requirement for Nextiva?",
        #     "Conference join/leave notification settings?",
        #     "Call2Teams account setup permissions?",
        #     "Panasonic UTG 200B/300B reset instructions?",
        #     "NextivaONE sync compatibility with Outlook/Google?",
        #     "Voyager Focus 2 wireless use without USB-A?",
        #     "Poly CCX reset default admin key?",
        #     "Auto-answer disabling for Panasonic UTG 200B/300B?",
        #     "BLF programming code for Panasonic KX-HDV230?",
        #     "Nextiva Unity call recording options?",
        #     "Poly Advanced settings default password?",
        #     "Panasonic KX-HDV-230 custom speed dial tags?",
        #     "Nextiva fax-only account verification process?",
        #     "Random call drops troubleshooting in Nextiva?",
        #     "Call routing for after-business hours?",
        #     "Nextiva X-650 reset guide?",
        #     "Fix for 10-11 minute call drops?",
        #     "Yealink W70B WebUI default login?",
        #     "USB connection effects on Voyager 4310/4320?",
        #     "Message Pro attachment size limit in NextivaONE?",
        #     "Nextiva support topics under 'Platform'?",
        #     "Poly SoundPoint factory reset variations?",
        #     "Custom date range setup in Nextiva Analytics?",
        #     "Alternate approach for resolving feature issues?",
        #     "License type for call center controls in NextivaONE?",
        #     "KMPIQ function in Nextiva Unity?",
        #     "Tool for reviewing phone transaction records?",
        #     "Inference Portal voice task template access?",
        #     "Correct SBC_OBP tag for Panasonic KX-HDV-230?",
        #     "Compatible headsets for NextivaONE call controls?",
        #     "macOS system requirements for NextivaONE?",
        #     "Max allowed participants in a Nextiva conference?",
        #     "Poly VVX factory reset default login?",
        #     "Adding integrations to NextivaONE?",
        #     "Poly CCX reset admin access credentials?",
        #     "Default admin password for Poly CCX reset?",
        #     "Pactolus setup needs for Panasonic KX-HDV-230?",
        #     "Available spec sheets for Cisco phones?",
        #     "Yealink headset setup prerequisites?",
        #     "Call center setting control licensing in NextivaONE?",
        #     "Process for requesting port push/cancel?",
        #     "Nextiva-supported GXW 4200 hardware versions?",
        #     "Ubiquiti EdgeMAX SIP ALG disabling steps?",
        #     "Poly VVX admin pass for factory reset?",
        #     "Required details for customer verification?",
        #     "Agent threshold function in call centers?",
        #     "Setting CommPilot Express status in Nextiva Unity?",
        #     "Panasonic KX-HDV-230 Shared Call Appearance tags?",
        #     "Grandstream GXW 4200 reset approach?"
        # ]
        document_embeddings = np.array([doc.get("embedding") for doc in documents_with_embeddings])
        initial_results, reranked_results = [], []
        
        for query in query_list:
            result_initial, result_reranked = semantic_search.search(
                query, chunks, document_embeddings
            )
            initial_results.append(result_initial)
            reranked_results.append(result_reranked)
        
        # Save results to disk
        ResultWriter.save_results(query_list, initial_results, reranked_results, output_dir)

        print("Results saved successfully!")
    
    except Exception as e:
        print(f"Error: {e}")

if __name__ == '__main__':
    main()
