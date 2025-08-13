from tqdm import tqdm
import pickle
import heapq
import copy
from collections import deque
from blist import sortedlist

def initialize_search(hnsw_graphs, scoring_fn):

    open_pq = []
    open_set = set() 
    closed_set = set()
    node_scores = {}
    
    # Evaluate the entire top HNSW layer
    for node in tqdm(hnsw_graphs[-1].vertices(), desc="Initializing Search", total=hnsw_graphs[-1].num_vertices()):
        node_id = int(node)
        
        # Graph tools is kind of stupid and keeps track of all nodes so we need
        # to filter just those with neighbors
        if len(hnsw_graphs[-1].get_all_neighbors(node_id)) == 0:
            continue

        score = scoring_fn(node_id)
            
        node_scores[node_id] = score
            
        heapq.heappush(open_pq, (score, (node_id, len(hnsw_graphs)-1)))
        
        open_set.add((node_id,len(hnsw_graphs)-1))

        
    print("NUMBER OF INITIAL TOP LEVEL NODES")
    print(len(open_set))
    print("NUMBER OF INITIAL SCORES")
    print(len(node_scores))
        
    return (open_pq,
            open_set,
            closed_set,
            node_scores)

def traverse_queue(
        open_pq,
        open_set,
        closed_set,
        hnsw_graphs,
        max_to_evaluate,
        node_scores,
        scoring_fn,
        save_positions = None):
    
    scores_evaluated = len(node_scores)    

    saves = []

    while scores_evaluated < max_to_evaluate:
        
        # This shouldn't happen but I have a check
        if len(open_pq) == 0:
            print("Priority Queue empty")
            return node_scores, saves
        
        # Pop the **LOWEST** score (I wrote this for DOCK so lower was better)
        score, (current_node, current_level) = heapq.heappop(open_pq)
        
        for neighbor in hnsw_graphs[current_level].get_all_neighbors(current_node):
            neighbor_id = int(neighbor)
            
            # Skip the neighbor if its been evaluated already or is already in the priority queue
            if (neighbor_id, current_level) in closed_set or (neighbor_id, current_level) in open_set:
                continue

            # Score the neighbor (or load its score if previously scored in a different layer)
            if neighbor_id not in node_scores:
                neighbor_score = scoring_fn(neighbor_id)
                node_scores[neighbor_id] = neighbor_score
                scores_evaluated += 1
                if scores_evaluated >= max_to_evaluate:
                    return node_scores, saves
                if save_positions is not None and scores_evaluated in save_positions:
                    print(f"Reached Save: {scores_evaluated}")
                    with open('/scratch/bhall/MAC1_500M_HNSW/mac1_100m_traversal_data.pkl', 'wb') as f:
                        pickle.dump(node_scores, f)
                    # saves.append(copy.deepcopy(node_scores))
            else:
                neighbor_score = node_scores[neighbor_id]
                
            open_set.add((neighbor_id, current_level))
            heapq.heappush(open_pq, (neighbor_score, (neighbor_id, current_level)))
            
            
        # In addition to neighbors on the current level, add the same node in the layer below
        # Make sure not already on bottom level
        if current_level != 0:
            # Make sure node wasn't already evaluated or already in queue
            if (current_node, current_level-1) not in closed_set and (current_node, current_level-1) not in open_set:
                    open_set.add((current_node, current_level-1))
                    heapq.heappush(open_pq, (score, (current_node, current_level-1)))
                    
        closed_set.add((current_node, current_level))

        print(f"Scores Evaluated: {scores_evaluated}")
        print(f"nodes closed: {len(closed_set)}")
        print(f"nodes open: {len(open_set)}\n")
        
    return node_scores, saves

def search_HNSW(hnsw_graphs, scoring_fn, num_to_search, save_positions=None):
    
    (open_pq_start, 
    open_set_start, 
    closed_set_start, 
    start_node_scores) = initialize_search(hnsw_graphs, scoring_fn)

    scores, saves = traverse_queue(
                open_pq_start,
                open_set_start,
                closed_set_start,
                hnsw_graphs,
                num_to_search,
                start_node_scores,
                scoring_fn,
                save_positions)

    return scores, saves


def initialize_bfs(
        hnsw_graphs,
        max_to_evaluate,
        scoring_fn, 
        score_percentile_threshold,
        save_positions = None):
    
    visited = set()
    layer_queues = [deque() for _ in range(len(hnsw_graphs))]

    top_level = len(hnsw_graphs) - 1
    for node in hnsw_graphs[top_level].vertices():
        node_id = int(node)
        if len(hnsw_graphs[top_level].get_all_neighbors(node_id)) == 0:
            continue
        layer_queues[top_level].append(node_id)
        visited.add(node_id)

    return traverse_bfs(
        layer_queues,
        visited,
        hnsw_graphs,
        max_to_evaluate,
        score_percentile_threshold,
        top_level,
        scoring_fn,
        save_positions=save_positions
    )


def traverse_bfs(
        layer_queues,
        visited,
        hnsw_graphs,
        max_to_evaluate,
        score_percentile_threshold,
        current_level,
        scoring_fn,
        node_scores=None,
        saves=None,
        backup_visited=None,
        save_positions=None):
    
    if node_scores is None:
        node_scores = {}
    if saves is None:
        saves = []
    if backup_visited is None:
        backup_visited = set()

    # Queues for BFS.
    # A regular queue for each layer and a backup in case we run out of things to traverse
    backup_queues = [deque() for _ in range(len(hnsw_graphs))]
    sorted_scores = sortedlist() # This is for efficient score threshold calculations
    current_traversal_scores = {}

    # saves = []
    while len(node_scores) < max_to_evaluate:

        # If we run out of things on the current level, go down
        if len(layer_queues[current_level]) == 0:
            current_level -= 1
            # If we exhaust all queues, go to the backup queue
            if current_level < 0:
                for level in range(len(hnsw_graphs)-1, -1, -1):
                    if len(backup_queues[level]) != 0:
                        layer_queues[level] = copy.deepcopy(backup_queues[level])
                        for node_id in backup_queues[level]:
                            visited.add(node_id)
                        backup_queues[level] = deque()
                        node_scores, saves = traverse_bfs(
                            layer_queues, 
                            visited, 
                            hnsw_graphs,
                            max_to_evaluate,
                            score_percentile_threshold,
                            level,
                            scoring_fn,
                            node_scores=node_scores,
                            saves = saves,
                            backup_visited=backup_visited,
                            save_positions=save_positions
                            )
                        # node_scores.update(backup_scores)
                        # for i, save in enumerate(backup_saves):
                        #     if len(saves) > i:
                        #         saves[i].update(save)
                        #     else:
                        #         saves.append(save)
                        if len(node_scores) >= max_to_evaluate:
                            return node_scores, saves 
                        else:
                            print('Think something went wrong')
                            break
                print('I think broke')
                return node_scores, saves
            else:
                continue


        # Pop next node in BFS queue
        current_node = layer_queues[current_level].popleft() 
        

        # Score the popped node
        if current_node not in node_scores:
            score = scoring_fn(current_node)
            node_scores[current_node] = score
            current_traversal_scores[current_node] = score
            sorted_scores.add(score)
            threshold_score = sorted_scores[int(len(sorted_scores) * score_percentile_threshold)]

            if len(node_scores) >= max_to_evaluate:
                return node_scores, saves
            if save_positions is not None and len(node_scores) in save_positions:
                saves.append(copy.deepcopy(node_scores))
        else:
            score = node_scores[current_node]
            if current_node not in current_traversal_scores:
                current_traversal_scores[current_node] = score
                sorted_scores.add(score)
                threshold_score = sorted_scores[int(len(sorted_scores) * score_percentile_threshold)]
        


        # If the score is worse than some threshold, only add neighbors and itself down a layer to backup
        if score > threshold_score:
            if current_level != 0:
                backup_queues[current_level-1].append(current_node) 

            for neighbor in hnsw_graphs[current_level].get_all_neighbors(current_node):
                neighbor_id = int(neighbor)
                if neighbor_id in visited or neighbor_id in backup_visited:
                    continue
                backup_queues[current_level].append(neighbor_id)
                backup_visited.add(neighbor_id)

            
            continue
        
        # If the score is good we should add this node to the lower level queue
        if current_level != 0:
            layer_queues[current_level-1].append(current_node)
        
        # Also add its neighbors to the queue
        # (don't necesarilly add them to the lower queue though because they
        # could score poorly)
        for neighbor in hnsw_graphs[current_level].get_all_neighbors(current_node):
            neighbor_id = int(neighbor)
            # Skip neighbors that have already been visited
            if neighbor_id in visited:
                continue
            layer_queues[current_level].append(neighbor_id)
            visited.add(neighbor_id)    
    
    return node_scores, saves

