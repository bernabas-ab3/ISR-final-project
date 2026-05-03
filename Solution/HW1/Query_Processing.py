from __future__ import division
import re
from collections import defaultdict
from string import digits
import string
import pickle

# Load pre-built index
with open("Pickles/inverted_index.p", "rb") as f:
    inverted_index = pickle.load(f)
with open("Pickles/doc_lengths.p", "rb") as f:
    doc_lengths = pickle.load(f)
with open("Pickles/cTF.p", "rb") as f:
    cTF = pickle.load(f)

D = len(doc_lengths)  # 1398
total_TF = []


def getTermVector(keyword, docid):
    if keyword in inverted_index:
        postings = inverted_index[keyword]
        for d, tf in postings:
            if d == docid:
                docLen = doc_lengths[docid]
                total_TF.append([keyword, sum(tf for _, tf in postings)])  # TTF
                return tf, docLen
    return 0, doc_lengths.get(docid, 0)


def queryProcessor(query):
    with open("C:\\Users\\hp\\Downloads\\Telegram Desktop\\Information-Retrieval\\Information-Retrieval\\HW1\\cranfield-trec-dataset-main\\stoplist.txt") as sfile:
        stopWords = sfile.readlines()
    stopWords = list(filter(None, stopWords))
    keywords = ""
    flag = 0
    for word in query.split():
        for sWord in stopWords:
            if (word == sWord.strip()):
                flag = 1
                break
        if (flag != 1):
            keywords += word + " "
        flag = 0
    keywords = keywords.translate(str.maketrans('', '', string.punctuation))
    return keywords.strip()


def getDocInfo(key, docFreq):
    if key in inverted_index:
        docids = [d for d, _ in inverted_index[key]]
        docFreq.append([key, len(docids)])
        return docids, docFreq
    return [], docFreq


def getParameters(query, qNo):
    docFreq = []
    keywords = queryProcessor(query)
    termVector = defaultdict(lambda: defaultdict(list))
    for key in keywords.split():
        docInfo, docFreq = getDocInfo(key, docFreq)
        print(docFreq)
        for docid in docInfo:
            tf, docLen = getTermVector(key, docid)
            termVector[docid][key].append(tf)
            termVector[docid][key].append(docLen)
    f = open('Pickles/docFreq%s.p' % qNo, 'wb')
    pickle.dump(docFreq, f)
    f.close()
    f = open('Pickles/termVector%s.p' % qNo, 'wb')
    pickle.dump(dict(termVector), f)
    f.close()
    return termVector


def queryMaker():
    f = open("C:\\Users\\hp\\Downloads\\Telegram Desktop\\Information-Retrieval\\Information-Retrieval\\HW1\\QueryUpdated.txt", 'r')
    queries = []
    for line in f:
        queries.append(re.sub(r'\s+', ' ', line).strip().translate(str.maketrans('', '', digits)))
    return queries


queries = queryMaker()
qNo = 0
for query in queries:
    qNo += 1
    termVector = getParameters(query, qNo)
    print("Created %d termVector" % qNo)

unique_TTF = []
for item in total_TF:
    if sorted(item) not in unique_TTF:
        unique_TTF.append(sorted(item))

print(unique_TTF)
f = open('Pickles/totalTF.p', 'wb')
pickle.dump(unique_TTF, f)
f.close()

