
import numpy as np
from tqdm.autonotebook import tqdm
from editdistance import eval as distance

def recall_at_k(hits, num_gt, k):
    if len(hits) == 0:
        return 0
    hits_at_k = hits[:k]
    return sum(hits_at_k) / num_gt

def dcg_at_k(hits, k):
    if len(hits) == 0:
        return 0
    if len(hits) == 1:
        return hits[0]
    k = min(k, len(hits))
    return hits[0] + sum(hits[i] / np.log2(i + 2) for i in range(1, k))

def ndcg_at_k(hits, num_gt, k):
    if len(hits) == 0:
        return 0
    idea_hits = np.zeros(len(hits), dtype=int)
    idea_hits[:num_gt] = 1
    idea_dcg = dcg_at_k(idea_hits, k)
    dcg = dcg_at_k(hits, k)
    return dcg/idea_dcg

def remove_seen(seen_titles, rec_list):
    return [rec for rec in rec_list if rec[0] not in seen_titles]

def remove_gt_catalog(rec_list, gt_catalog):
    return [rec for rec in rec_list if rec in gt_catalog]

def evaluate_direct_match_truncate(item, k, seen_field, rec_field, gt_field, gt_catalog):
    rec_list_raw = item[rec_field]
    seen_titles = item[seen_field]
    rec_list_raw = remove_gt_catalog(remove_seen(seen_titles, rec_list_raw), gt_catalog)
    groundtruths = item[gt_field]
    
    hits = np.zeros(len(rec_list_raw), dtype=int)
    for gt in groundtruths:
        name_match_results = [distance(gt[0], rec[0]) for rec in rec_list_raw]
        year_match_results = [np.abs(int(gt[1])-int(rec[1])) for rec in rec_list_raw]
        matched = False
        for i, (name_res, year_res) in enumerate(
            zip(name_match_results, year_match_results)
        ):
            if name_res == 0 and year_res <= 2 and not matched:
                hits[i] = 1
                matched = True

    num_gt = len(groundtruths)
    recall = recall_at_k(hits, num_gt, k)
    ndcg = ndcg_at_k(hits, num_gt, k)
    return recall, ndcg


from multiprocessing import Pool, cpu_count

# These will be set in each worker process
shared_test_data = None
shared_rec_field = None
shared_gt_catalog = None

# def init_worker(test_data, rec_field, gt_catalog):
#     global shared_test_data, shared_rec_field, shared_gt_catalog
#     shared_test_data = test_data
#     shared_rec_field = rec_field
#     shared_gt_catalog = gt_catalog

# def calculate_top_k_metrics(k):
#     results_k = []
#     errors_k = set()
#     # Show tqdm only for the first k (or any k you choose)
#     show_progress = (k == 20)  # or any logic you prefer
#     iterable = tqdm(shared_test_data, desc=f"Proc k={k}") if show_progress else shared_test_data
#     for i, item in enumerate(iterable):
#         try:
#             results_k.append(
#                 evaluate_direct_match_truncate(
#                     item, k, 
#                     rec_field=shared_rec_field, 
#                     gt_field="groundtruth_with_release_year", 
#                     gt_catalog=shared_gt_catalog
#                 )
#             )
#         except:
#             results_k.append((0,0))
#             errors_k.add(i)
#     return k, results_k, errors_k

# These will be set in each worker process
shared_test_data = None
shared_rec_field = None
shared_gt_catalog = None
shared_k_list = None
shared_rec_field_list = None

def init_worker(test_data, rec_field, gt_catalog, 
                k_list=[1, 2, 5, 10, 15, 20], rec_field_list=None):
    global shared_test_data, shared_rec_field, shared_gt_catalog
    global shared_k_list, shared_rec_field_list
    
    shared_test_data = test_data
    shared_rec_field = rec_field
    shared_gt_catalog = gt_catalog
    shared_k_list = k_list
    shared_rec_field_list = rec_field_list

def calculate_top_k_metrics(args):
    use_global_reflect_field = True
    if isinstance(args, (tuple, list)) and len(args) == 2:
        k, reflect_field = args
        use_global_reflect_field = False
    else:
        k = args
        reflect_field = None

    results_k = []
    errors_k = set()
    # Show tqdm only for the largest reflect_field and largest k
    show_progress = (
        (reflect_field == shared_rec_field_list[-1] if reflect_field is not None else True)
        and k == shared_k_list[-1]
    )
    iterable = tqdm(shared_test_data, desc=f"Proc k={k}, reflect={reflect_field}") if show_progress else shared_test_data
    for i, item in enumerate(iterable):
        try:
            results_k.append(
                evaluate_direct_match_truncate(
                    item, k, 
                    rec_field=reflect_field if reflect_field is not None else shared_rec_field, 
                    gt_field="groundtruth_with_release_year", 
                    gt_catalog=shared_gt_catalog
                )
            )
        except Exception as e:
            results_k.append((0,0))
            errors_k.add(i)
            
    if use_global_reflect_field:
        return k, results_k, errors_k
    return k, reflect_field, results_k, errors_k
    

test_data_with_rec_filtered_global = None
k_list_global = None
gt_catalog_global = None
rec_field_global = None

def init_worker_remap_eval(test_data_with_rec_filtered, k_list, rec_field, gt_catalog):
    global test_data_with_rec_filtered_global, k_list_global, rec_field_global, gt_catalog_global
    test_data_with_rec_filtered_global = test_data_with_rec_filtered
    k_list_global = k_list
    rec_field_global = rec_field
    gt_catalog_global = gt_catalog

def process_remap_eval(args):
    weight_title_title_sim, weight_conv_title_sim, K, max_processes, idx, total_tasks = args

    errors = set()
    results = {k:[] for k in k_list_global}
    show_tqdm = ((idx+1) % max_processes == 0 or idx == total_tasks-1)  # last in block or very last

    for k in k_list_global:
        if show_tqdm:
            iterable = tqdm(test_data_with_rec_filtered_global, 
                            total=len(test_data_with_rec_filtered_global),
                            desc=f"Eval {weight_title_title_sim:.2f}_{weight_conv_title_sim:.2f}_top{k}")
        else:
            iterable = test_data_with_rec_filtered_global

        for i, item in enumerate(iterable):
            try:
                results[k].append(
                    evaluate_direct_match_truncate(
                        item, k,
                        seen_field="seen_titles",
                        rec_field=f"{rec_field_global}_{weight_title_title_sim:.2f}_{weight_conv_title_sim:.2f}", 
                        gt_field="groundtruth_with_release_year", 
                        gt_catalog=gt_catalog_global
                    )
                )
            except:
                results[k].append((0,0))
                errors.add(i)

    recalls = {k:[res[0] for res in results[k]] for k in k_list_global}
    ndcgs = {k:[res[1] for res in results[k]] for k in k_list_global}

    metrics_filtered = (recalls, ndcgs)
    avg_recalls_filtered = {k:np.mean(recalls[k]) for k in k_list_global}
    avg_ndcgs_filtered = {k:np.mean(ndcgs[k]) for k in k_list_global}
    avg_metrics_filtered = (avg_recalls_filtered, avg_ndcgs_filtered)

    return (weight_title_title_sim, weight_conv_title_sim, metrics_filtered, avg_metrics_filtered, len(errors))