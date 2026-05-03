import os
import re

os.makedirs('Files', exist_ok=True)
with open('cranfield-trec-dataset-main/cran.qry.txt', 'r', encoding='utf-8') as fin:
    text = fin.read()
queries = re.findall(r'<title>\s*(.*?)\s*</title>', text, re.DOTALL | re.IGNORECASE)
with open('Files/QueryUpdated.txt', 'w', encoding='utf-8') as fout:
    fout.write('\n'.join(q.strip() for q in queries) + '\n')
print(f'Created Files/QueryUpdated.txt with {len(queries)} queries')
