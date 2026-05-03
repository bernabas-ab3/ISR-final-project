import time
import os
import re
from collections import Counter, defaultdict
import pickle

# Path to Cranfield document collection
path = "C:\\Users\\hp\\Downloads\\Telegram Desktop\\Information-Retrieval\\Information-Retrieval\\HW1\\cranfield-trec-dataset-main\\cran.all.1400.xml"  # Adjust this path to your Cranfield document collection file
start_time = time.time()
i = 0

os.makedirs("Pickles", exist_ok=True)

# Load and parse documents
file = open(path)
content = file.read()
file.close()

doc_pattern = re.compile(r'<doc>(.*?)</doc>', re.DOTALL | re.IGNORECASE)
docs = doc_pattern.findall(content)
documents = {}
inverted_index = defaultdict(list)
doc_lengths = {}
docNo = []

for doc in docs:
    i += 1
    docno_match = re.search(r'<DOCNO>(.*?)</DOCNO>', doc, re.IGNORECASE)
    if docno_match:
        docno = docno_match.group(1).strip()
        docNo.append(docno)
        text_match = re.search(r'<TEXT>(.*?)</TEXT>', doc, re.DOTALL | re.IGNORECASE)
        if text_match:
            text = text_match.group(1)
            documents[docno] = text
            # Process text for inverted index
            words = re.findall(r'\b\w+\b', text.lower())
            doc_lengths[docno] = len(words)
            tf = defaultdict(int)
            for word in words:
                tf[word] += 1
            for word, freq in tf.items():
                inverted_index[word].append((docno, freq))
    print("Processed %d document" % i)

# Save data
with open("Pickles/documents.p", "wb") as f:
    pickle.dump(documents, f)
with open("Pickles/inverted_index.p", "wb") as f:
    pickle.dump(inverted_index, f)
with open("Pickles/doc_lengths.p", "wb") as f:
    pickle.dump(doc_lengths, f)
with open("Pickles/docIDs.txt", "wb") as f:
    pickle.dump(docNo, f)

# Collection term frequencies
cTF = []
for term, postings in inverted_index.items():
    total_tf = sum(tf for _, tf in postings)
    cTF.append((term, total_tf))
with open("Pickles/cTF.p", "wb") as f:
    pickle.dump(cTF, f)

D = len(documents)
V = len(inverted_index)
avg_doc_len = sum(doc_lengths.values()) / D

print(f"Total documents: {D}")
print(f"Vocabulary size: {V}")
print(f"Average doc length: {avg_doc_len}")

temp = time.time() - start_time
hours = int(temp // 3600)
temp = temp - 3600 * hours
minutes = int(temp // 60)
seconds = temp - 60 * minutes
print('%d:%d:%d' % (hours, minutes, seconds))


