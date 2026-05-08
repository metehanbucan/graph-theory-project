import random
import math

def load_graph(file_path):
    graph = {}
    with open(file_path, 'r') as f:
        for line in f:
            u, v = line.strip().split()

            if u not in graph:
                graph[u] = set()
            if v not in graph:
                graph[v] = set()
            graph[u].add(v)
            graph[v].add(u)
    return graph

def split_data(graph, test_ratio = 0.2):
    edges = set()
    for u in graph:
        for v in graph[u]:
            if u < v:
                edges.add((u,v))
    edges = list(edges)
    random.shuffle(edges)

    test_sizes = int(len(edges) * test_ratio)
    test_edges = edges[:test_sizes]
    train_edges = edges[test_sizes:]

    train_graph = {node: set() for node in graph}
    for u, v in train_edges:
        train_graph[u].add(v)
        train_graph[v].add(u)
    
    nodes = list(graph.keys())
    negative_test_edges = set()

    while len(negative_test_edges) < test_sizes:
        u,v = random.sample(nodes,2)

        if v not in graph[u] and u != v:
            edge = (u,v) if u < v else (v,u)
            negative_test_edges.add(edge)

    return train_graph, test_edges, list(negative_test_edges)

def adamic_adar_score(train_graph, u, v):
    if u not in train_graph or v not in train_graph:
        return 0.0
    common_neighbors = train_graph[u].intersection(train_graph[v])
    score = 0.0

    for neighbor in common_neighbors:
        degree = len(train_graph[neighbor])

        if degree > 1:
            score += 1.0 / math.log(degree)
    
    return score

def evaluate_accuracy(train_graph, positive_edges, negative_edges):
    pos_scores = [adamic_adar_score(train_graph, u, v) for u,v in positive_edges]
    neg_scores = [adamic_adar_score(train_graph, u,v) for u,v in negative_edges]

    all_scores = pos_scores + neg_scores
    threshold = sum(all_scores) / len(all_scores) if all_scores else 0

    correct_predictions = 0

    for score in pos_scores:
        if score >= threshold:
            correct_predictions += 1

    for score in neg_scores:
        if score < threshold:
            correct_predictions += 1
    
    total_predictions = len(pos_scores) + len(neg_scores)
    accuracy = correct_predictions / total_predictions
    return accuracy, threshold

if __name__ == "__main__":
    # SNAP veri setinin dosya adı
    dataset_path = "data/facebook_combined.txt" 
    
    print("1. Veri seti okunuyor ve graf oluşturuluyor...")
    full_graph = load_graph(dataset_path)
    print(f"   -> Toplam Düğüm (Kullanıcı) Sayısı: {len(full_graph)}")
    
    print("2. Veriler Eğitim (%80) ve Test (%20) olarak ayrılıyor...")
    train_graph, pos_edges, neg_edges = split_data(full_graph, test_ratio=0.2)
    
    print("3. Tahminler yapılıyor ve doğruluk hesaplanıyor... Lütfen bekleyin.")
    # Not: 4000 kullanıcı ve on binlerce bağlantı olduğu için bu işlem 
    # bilgisayarının hızına göre birkaç saniye/dakika sürebilir.
    accuracy, threshold = evaluate_accuracy(train_graph, pos_edges, neg_edges)
    
    print("\n" + "="*40)
    print("        PROJE SONUÇ RAPORU        ")
    print("="*40)
    print(f"Test Edilen Gerçek Bağlantı Sayısı : {len(pos_edges)}")
    print(f"Test Edilen Sahte Bağlantı Sayısı  : {len(neg_edges)}")
    print(f"Karar Eşiği (Threshold)            : {threshold:.4f}")
    print(f"Algoritma Doğruluk Oranı (Accuracy): %{accuracy * 100:.2f}")
    print("="*40)