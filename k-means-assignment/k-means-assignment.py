def k_means_assignment(points, centroids):
    assignments = []
    
    for p in points:
        best_idx = 0
        min_dist = float('inf')
        
        for idx, c in enumerate(centroids):
            dist = sum((p_d - c_d) ** 2 for p_d, c_d in zip(p, c))
            
            if dist < min_dist:
                min_dist = dist
                best_idx = idx
                
        assignments.append(best_idx)
        
    return assignments


