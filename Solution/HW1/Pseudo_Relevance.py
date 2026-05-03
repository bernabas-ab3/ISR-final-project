from Create_Index import *
import math
from operator import itemgetter
from collections import defaultdict
import re
import pickle

# Load pre-built data
with open("Pickles/inverted_index.p", "rb") as f:
    inverted_index = pickle.load(f)
with open("Pickles/doc_lengths.p", "rb") as f:
    doc_lengths = pickle.load(f)
with open("Pickles/cTF.p", "rb") as f:
    cTF = pickle.load(f)

D = len(doc_lengths)  # Number of documents
V = len(inverted_index)  # Vocabulary size
avg_doc_len = sum(doc_lengths.values()) / D

# BM25 parameters
k1 = 1.5
b = 0.75

def bm25_score(query_terms, docid):
    score = 0
    for term in query_terms:
        if term not in inverted_index:
            continue
        df = len(inverted_index[term])
        idf = math.log((D - df + 0.5) / (df + 0.5))
        postings = dict(inverted_index[term])
        if docid not in postings:
            continue
        tf = postings[docid]
        doc_len = doc_lengths[docid]
        score += idf * (tf * (k1 + 1)) / (tf + k1 * (1 - b + b * doc_len / avg_doc_len))
    return score

def search(query, top_k=10):
    query_terms = re.findall(r'\b\w+\b', query.lower())
    scores = {}
    for docid in documents:
        scores[docid] = bm25_score(query_terms, docid)
    sorted_scores = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return [docid for docid, score in sorted_scores[:top_k]]

def get_term_vector(query_terms):
    term_vector = defaultdict(dict)
    for term in query_terms:
        if term in inverted_index:
            for docid, tf in inverted_index[term]:
                term_vector[docid][term] = (tf, doc_lengths[docid])
    return term_vector

def UnigramLM_Laplace(qNo, termVector):
    keys = set()
    for doc_id in termVector:
        for key in termVector[doc_id]:
            keys.add(key)
    keys = list(keys)

    docScoreDict = {}
    for word in keys:
        for docid in termVector:
            dict = termVector[docid]
            if word in dict:
                tfwd = dict[word][0]
                docLen = dict[word][1]
                score = float(tfwd + 1) / float(docLen + V)
            else:
                docLen = list(dict.values())[0][1] if dict else 0  # Get docLen from any term
                score = float(1) / float(docLen + V)
            if docid not in docScoreDict:
                docScoreDict[docid] = 0.0
            docScoreDict[docid] += math.log(score)
    DocScore = []
    for score_key in docScoreDict.keys():
        DocScore.append((score_key, docScoreDict[score_key]))
    DocScore.sort(key=itemgetter(1), reverse=True)

    with open('UnigramLMLaplace_Results.txt', 'w') as queryResults:  # Changed to 'w' to overwrite
        rank = 1
        for ds in DocScore:
            queryResults.write('%s Q0 %s %d %f Exp\n' % (qNo, ds[0], rank, ds[1]))
            if rank == 1000:
                break
            rank += 1

def JM_BackgroundSmoothing(termVector, key):
    pML = 0
    for docid in termVector:
        if key in termVector[docid]:
            tf = termVector[docid][key][0]
            docLen = termVector[docid][key][1]
            pML += tf / docLen
        else:
            docLen = list(termVector[docid].values())[0][1] if termVector[docid] else 0
            pML += 0  # tf=0
    pML /= D
    return pML

def UnigramLM_JelinekMercer(qNo, termVector):
    keys = set()
    for doc_id in termVector:
        for key in termVector[doc_id]:
            keys.add(key)
    keys = list(keys)
    l = 0.2
    docScoreDict = {}
    for word in keys:
        for docid in termVector:
            dict = termVector[docid]
            if word in dict:
                tfwd = dict[word][0]
                docLen = dict[word][1]
                pML = list(filter(lambda x: x[0] == word, cTF))[0][1] / V  # cTF is list of (term, total_tf)
                score = float(l * float(tfwd / docLen)) + (float(1 - l) * pML)
            else:
                docLen = list(dict.values())[0][1] if dict else 0
                pML = list(filter(lambda x: x[0] == word, cTF))[0][1] / V
                score = (float(1 - l) * pML)
            if docid not in docScoreDict:
                docScoreDict[docid] = 0.0
            docScoreDict[docid] += math.log(score)
    DocScore = []
    for score_key in docScoreDict.keys():
        DocScore.append((score_key, docScoreDict[score_key]))
    DocScore.sort(key=itemgetter(1), reverse=True)
    with open('UnigramLMJM_Results_File.txt', 'w') as queryResults:  # Changed to 'w'
        rank = 1
        for ds in DocScore:
            queryResults.write('%s Q0 %s %d %f Exp\n' % (qNo, ds[0], rank, ds[1]))
            if rank == 1000:
                break
            rank += 1

# Example query
query = "what is the basic mechanism of the transonic aileron buzz"
qNo = "001"

# Initial retrieval
initial_docs = search(query, 10)
print("Initial docs:", initial_docs)

# Pseudo relevance feedback: expand query with terms from top docs
expanded_terms = set(re.findall(r'\b\w+\b', query.lower()))
for docid in initial_docs:
    words = re.findall(r'\b\w+\b', documents[docid].lower())
    expanded_terms.update(words)

term_vector = get_term_vector(expanded_terms)

# Run the models
UnigramLM_Laplace(qNo, term_vector)
UnigramLM_JelinekMercer(qNo, term_vector)