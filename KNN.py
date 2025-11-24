import math

# --- Bonus: Min-Max Normalization ---
def normalize(data):
    # data = [ (features, label), ... ]
    features = [row[0] for row in data]

    # Get column-wise statistics
    cols = list(zip(*features))
    mins = [min(col) for col in cols]
    maxs = [max(col) for col in cols]

    normalized = []
    for x, label in data:
        norm_x = [
            (x[i] - mins[i]) / (maxs[i] - mins[i]) if maxs[i] != mins[i] else 0
            for i in range(len(x))
        ]
        normalized.append((norm_x, label))

    return normalized, mins, maxs


def normalize_point(point, mins, maxs):
    return [
        (point[i] - mins[i]) / (maxs[i] - mins[i]) if maxs[i] != mins[i] else 0
        for i in range(len(point))
    ]


# --- KNN FUNCTION ---
def predict_knn(new_point, data, k):
    normalized_data, mins, maxs = normalize(data)
    new_point = normalize_point(new_point, mins, maxs)

    distances = []
    for features, label in normalized_data:
        dist = math.sqrt(sum((features[i] - new_point[i]) ** 2 for i in range(len(features))))
        distances.append((dist, label))

    distances.sort(key=lambda x: x[0])

    neighbors = distances[:k]
    classes = [label for _, label in neighbors]

    prediction = max(set(classes), key=classes.count)
    return prediction


# --- EXAMPLE USAGE ---
data = [
    ([4.7, 1.4], "Setosa"),
    ([5.0, 1.5], "Setosa"),
    ([6.4, 4.5], "Versicolor"),
    ([6.9, 4.9], "Versicolor"),
    ([7.2, 5.8], "Virginica"),
    ([7.9, 6.4], "Virginica")
]

new_point = [6.0, 4.0]
k = 3

result = predict_knn(new_point, data, k)
print("Predicted class:", result)
