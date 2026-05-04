import os
import re
import pandas as pd
from sklearn.cluster import DBSCAN
from sentence_transformers import SentenceTransformer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
import joblib

# Load the dataset
df = pd.read_csv("training/dataset/synthetic_logs.csv")
print(df.head())

# Explore data
print("Unique sources:", df['source'].unique())
print("Unique labels:", df['target_label'].unique())

# Sample specific entries
print(df[df['target_label'] == 'System Notification'].sample(10))
print(df[df['log_message'].str.startswith("System reboot initiated by user")])

# Sentence embedding
model = SentenceTransformer('all-MiniLM-L6-v2')
embeddings = model.encode(df['log_message'].tolist())

# Clustering with DBSCAN
dbscan = DBSCAN(eps=0.2, min_samples=1, metric='cosine')
clusters = dbscan.fit_predict(embeddings)

df['cluster'] = clusters
print(df.head())

# Group by cluster to inspect patterns
clustered_logs = df.groupby('cluster')['log_message'].apply(list)
sorted_clusters = clustered_logs.sort_values(key=lambda x: x.map(len), ascending=False)

print("\nClustered Patterns:")
for cluster_id, messages in sorted_clusters.items():
    if len(messages) > 10:
        print(f"\nCluster {cluster_id}:")
        for msg in messages[:5]:
            print(f"  {msg}")

# Regex-based classification
def classify_with_regex(log_message):
    regex_patterns = {
        r"User User\d+ logged (in|out).": "User Action",
        r"Backup (started|ended) at .*": "System Notification",
        r"Backup completed successfully.": "System Notification",
        r"System updated to version .*": "System Notification",
        r"File .* uploaded successfully by user .*": "System Notification",
        r"Disk cleanup completed successfully.": "System Notification",
        r"System reboot initiated by user .*": "System Notification",
        r"Account with ID .* created by .*": "User Action"
    }
    for pattern, label in regex_patterns.items():
        if re.search(pattern, log_message):
            return label
    return None

# Test regex classifier
print(classify_with_regex("User User123 logged in."))
print(classify_with_regex("System reboot initiated by user User179."))
print(classify_with_regex("Hey you, chill bro"))

# Apply regex to entire dataset
df['regex_label'] = df['log_message'].apply(classify_with_regex)

# Logs that didn't match regex patterns
df_non_regex = df[df['regex_label'].isnull()].copy()
print("Non-regex matched logs:", df_non_regex.shape)

# Split based on source
df_legacy = df_non_regex[df_non_regex['source'] == "LegacyCRM"]
df_non_legacy = df_non_regex[df_non_regex['source'] != "LegacyCRM"]
print("Non-legacy unmatched logs:", df_non_legacy.shape)

# Embeddings for unmatched non-legacy logs
embeddings_filtered = model.encode(df_non_legacy['log_message'].tolist())

# Prepare for classification
X = embeddings_filtered
y = df_non_legacy['target_label'].values

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Train classifier
clf = LogisticRegression(max_iter=1000)
clf.fit(X_train, y_train)

# Predict and evaluate
y_predict = clf.predict(X_test)
report = classification_report(y_test, y_predict)
print("\nClassification Report:\n", report)

# Save model
model_dir = '../models'
os.makedirs(model_dir, exist_ok=True)
joblib.dump(clf, os.path.join(model_dir, 'log_classifier.joblib'))
print(f"\nModel saved to {model_dir}/log_classifier.joblib")
