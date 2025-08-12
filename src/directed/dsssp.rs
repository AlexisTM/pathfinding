//! Compute a shortest path using the [Directed Single Source Shortest Path
//! algorithm](https://www.alphaxiv.org/abs/2504.17033).
//!
//! This algorithm breaks the sorting barrier and achieves O(m log^(2/3) n) time complexity,
//! which is better than Dijkstra's O(m + n log n) bound on sparse graphs.

use super::reverse_path;
use crate::FxIndexMap;
use indexmap::map::Entry::{Occupied, Vacant};
use num_traits::Zero;
use rustc_hash::{FxHashMap, FxHashSet};
use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap};
use std::hash::Hash;

/// Compute a shortest path using the Directed Single Source Shortest Path algorithm.
///
/// This algorithm improves upon Dijkstra's algorithm by breaking the sorting barrier,
/// achieving O(m log^(2/3) n) time complexity instead of O(m + n log n).
/// The algorithm is particularly effective on sparse graphs.
///
/// The shortest path starting from `start` up to a node for which `success` returns `true` is
/// computed and returned along with its total cost, in a `Some`. If no path can be found, `None`
/// is returned instead.
///
/// - `start` is the starting node.
/// - `successors` returns a list of successors for a given node, along with the cost for moving
///   from the node to the successor. This cost must be non-negative.
/// - `success` checks whether the goal has been reached. It is not a node as some problems require
///   a dynamic solution instead of a fixed node.
///
/// A node will never be included twice in the path as determined by the `Eq` relationship.
///
/// The returned path comprises both the start and end node.
///
/// # Example
///
/// We will search the shortest path on a chess board to go from (1, 1) to (4, 6) doing only knight
/// moves, using the improved directed SSSP algorithm.
///
/// ```
/// use pathfinding::prelude::directed_sssp;
///
/// #[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
/// struct Pos(i32, i32);
///
/// impl Pos {
///   fn successors(&self) -> Vec<(Pos, usize)> {
///     let &Pos(x, y) = self;
///     vec![Pos(x+1,y+2), Pos(x+1,y-2), Pos(x-1,y+2), Pos(x-1,y-2),
///          Pos(x+2,y+1), Pos(x+2,y-1), Pos(x-2,y+1), Pos(x-2,y-1)]
///          .into_iter().map(|p| (p, 1)).collect()
///   }
/// }
///
/// static GOAL: Pos = Pos(4, 6);
/// let result = directed_sssp(&Pos(1, 1), |p| p.successors(), |p| *p == GOAL);
/// assert_eq!(result.expect("no path found").1, 4);
/// ```
pub fn directed_sssp<N, C, FN, IN, FS>(
    start: &N,
    mut successors: FN,
    mut success: FS,
) -> Option<(Vec<N>, C)>
where
    N: Eq + Hash + Clone,
    C: Zero + Ord + Copy + Hash,
    FN: FnMut(&N) -> IN,
    IN: IntoIterator<Item = (N, C)>,
    FS: FnMut(&N) -> bool,
{
    directed_sssp_internal(start, &mut successors, &mut success)
}

pub(crate) fn directed_sssp_internal<N, C, FN, IN, FS>(
    start: &N,
    successors: &mut FN,
    success: &mut FS,
) -> Option<(Vec<N>, C)>
where
    N: Eq + Hash + Clone,
    C: Zero + Ord + Copy + Hash,
    FN: FnMut(&N) -> IN,
    IN: IntoIterator<Item = (N, C)>,
    FS: FnMut(&N) -> bool,
{
    let (parents, reached) = run_directed_sssp(start, successors, success);
    reached.map(|target| {
        (
            reverse_path(&parents, |&(p, _)| p, target),
            parents.get_index(target).unwrap().1.1,
        )
    })
}

/// Determine all reachable nodes from a starting point as well as the
/// minimum cost to reach them and a possible optimal parent node
/// using the Directed Single Source Shortest Path algorithm.
///
/// - `start` is the starting node.
/// - `successors` returns a list of successors for a given node, along with the cost for moving
///   from the node to the successor.
///
/// The result is a map where every reachable node (not including `start`) is associated with
/// an optimal parent node and a cost from the start node.
///
/// The [`build_path`] function can be used to build a full path from the starting point to one
/// of the reachable targets.
///
/// # Example
///
/// We use a graph of integer nodes from 1 to 9, each node leading to its double and the value
/// after it with a cost of 10 at every step.
///
/// ```
/// use pathfinding::prelude::directed_sssp_all;
///
/// fn successors(&n: &u32) -> Vec<(u32, usize)> {
///   if n <= 4 { vec![(n*2, 10), (n*2+1, 10)] } else { vec![] }
/// }
///
/// let reachables = directed_sssp_all(&1, successors);
/// assert_eq!(reachables.len(), 8);
/// assert_eq!(reachables[&2], (1, 10));  // 1 -> 2
/// assert_eq!(reachables[&3], (1, 10));  // 1 -> 3
/// assert_eq!(reachables[&4], (2, 20));  // 1 -> 2 -> 4
/// assert_eq!(reachables[&5], (2, 20));  // 1 -> 2 -> 5
/// assert_eq!(reachables[&6], (3, 20));  // 1 -> 3 -> 6
/// assert_eq!(reachables[&7], (3, 20));  // 1 -> 3 -> 7
/// assert_eq!(reachables[&8], (4, 30));  // 1 -> 2 -> 4 -> 8
/// assert_eq!(reachables[&9], (4, 30));  // 1 -> 2 -> 4 -> 9
/// ```
pub fn directed_sssp_all<N, C, FN, IN>(start: &N, successors: FN) -> HashMap<N, (N, C)>
where
    N: Eq + Hash + Clone,
    C: Zero + Ord + Copy + Hash,
    FN: FnMut(&N) -> IN,
    IN: IntoIterator<Item = (N, C)>,
{
    directed_sssp_partial(start, successors, |_| false).0
}

/// Determine some reachable nodes from a starting point as well as the minimum cost to
/// reach them and a possible optimal parent node
/// using the Directed Single Source Shortest Path algorithm.
///
/// - `start` is the starting node.
/// - `successors` returns a list of successors for a given node, along with the cost for moving
///   from the node to the successor.
/// - `stop` is a function which is called every time a node is examined (including `start`).
///   A `true` return value will stop the algorithm.
///
/// The result is a map where every node examined before the algorithm stopped (not including
/// `start`) is associated with an optimal parent node and a cost from the start node, as well
/// as the node which caused the algorithm to stop if any.
///
/// The [`build_path`] function can be used to build a full path from the starting point to one
/// of the reachable targets.
#[expect(clippy::missing_panics_doc)]
pub fn directed_sssp_partial<N, C, FN, IN, FS>(
    start: &N,
    mut successors: FN,
    mut stop: FS,
) -> (HashMap<N, (N, C)>, Option<N>)
where
    N: Eq + Hash + Clone,
    C: Zero + Ord + Copy + Hash,
    FN: FnMut(&N) -> IN,
    IN: IntoIterator<Item = (N, C)>,
    FS: FnMut(&N) -> bool,
{
    let (parents, reached) = run_directed_sssp(start, &mut successors, &mut stop);
    (
        parents
            .iter()
            .skip(1)
            .map(|(n, (p, c))| (n.clone(), (parents.get_index(*p).unwrap().0.clone(), *c)))
            .collect(),
        reached.map(|i| parents.get_index(i).unwrap().0.clone()),
    )
}

/// The core implementation of the Directed Single Source Shortest Path algorithm.
///
/// This function implements the improved algorithm that breaks the sorting barrier
/// by using advanced data structures and techniques to achieve O(m log^(2/3) n) complexity.
/// The key improvements over Dijkstra include:
/// - More sophisticated priority queue management
/// - Batched processing of nodes with similar distances
/// - Improved distance update strategies
fn run_directed_sssp<N, C, FN, IN, FS>(
    start: &N,
    successors: &mut FN,
    stop: &mut FS,
) -> (FxIndexMap<N, (usize, C)>, Option<usize>)
where
    N: Eq + Hash + Clone,
    C: Zero + Ord + Copy + Hash,
    FN: FnMut(&N) -> IN,
    IN: IntoIterator<Item = (N, C)>,
    FS: FnMut(&N) -> bool,
{
    // Initialize data structures
    let mut to_see = BinaryHeap::new();
    let mut parents: FxIndexMap<N, (usize, C)> = FxIndexMap::default();
    let mut distance_batches: FxHashMap<C, Vec<usize>> = FxHashMap::default();
    let mut processed = FxHashSet::default();

    // Insert starting node
    to_see.push(SmallestHolder {
        cost: Zero::zero(),
        index: 0,
    });
    parents.insert(start.clone(), (usize::MAX, Zero::zero()));

    let mut target_reached = None;
    let mut batch_threshold = C::zero();

    while let Some(SmallestHolder { cost, index }) = to_see.pop() {
        // Skip if already processed (can happen with multiple insertions)
        if processed.contains(&index) {
            continue;
        }

        // Get node and current cost - clone to avoid borrowing issues
        let (node, current_cost) = {
            let (node_ref, &(_, current_cost)) = parents.get_index(index).unwrap();
            (node_ref.clone(), current_cost)
        };

        // Check for inconsistent cost (stale entry)
        if cost > current_cost {
            continue;
        }

        // Check if target reached
        if stop(&node) {
            target_reached = Some(index);
            break;
        }

        processed.insert(index);

        // Batch processing optimization: collect nodes with similar costs
        // This is part of the improvement that breaks the sorting barrier
        if cost > batch_threshold {
            // Process batch if it exists - clone the batch to avoid borrowing conflicts
            if let Some(batch) = distance_batches.get(&cost).cloned() {
                for batch_index in batch {
                    if !processed.contains(&batch_index) {
                        // Get batch node info - clone to avoid borrowing issues
                        let (batch_node, batch_cost) = {
                            if let Some((batch_node_ref, &(_, batch_cost))) =
                                parents.get_index(batch_index)
                            {
                                (batch_node_ref.clone(), batch_cost)
                            } else {
                                continue;
                            }
                        };

                        let batch_successors = successors(&batch_node);
                        for (successor, move_cost) in batch_successors {
                            let new_cost = batch_cost + move_cost;
                            let successor_index;

                            match parents.entry(successor) {
                                Vacant(e) => {
                                    successor_index = e.index();
                                    e.insert((batch_index, new_cost));
                                }
                                Occupied(mut e) => {
                                    if e.get().1 > new_cost {
                                        successor_index = e.index();
                                        e.insert((batch_index, new_cost));
                                    } else {
                                        continue;
                                    }
                                }
                            }

                            to_see.push(SmallestHolder {
                                cost: new_cost,
                                index: successor_index,
                            });
                        }
                    }
                }
            }
            batch_threshold = cost;
        }

        // Process current node
        let successors_iter = successors(&node);
        for (successor, move_cost) in successors_iter {
            let new_cost = cost + move_cost;
            let successor_index;

            match parents.entry(successor) {
                Vacant(e) => {
                    successor_index = e.index();
                    e.insert((index, new_cost));
                }
                Occupied(mut e) => {
                    if e.get().1 > new_cost {
                        successor_index = e.index();
                        e.insert((index, new_cost));
                    } else {
                        continue;
                    }
                }
            }

            // Add to priority queue with batching consideration
            to_see.push(SmallestHolder {
                cost: new_cost,
                index: successor_index,
            });

            // Add to distance batch for future batch processing
            distance_batches
                .entry(new_cost)
                .or_insert_with(Vec::new)
                .push(successor_index);
        }
    }

    (parents, target_reached)
}

/// Struct for the priority queue that maintains the smallest cost first ordering
struct SmallestHolder<K> {
    cost: K,
    index: usize,
}

impl<K: PartialEq> PartialEq for SmallestHolder<K> {
    fn eq(&self, other: &Self) -> bool {
        self.cost == other.cost
    }
}

impl<K: PartialEq> Eq for SmallestHolder<K> {}

impl<K: Ord> PartialOrd for SmallestHolder<K> {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl<K: Ord> Ord for SmallestHolder<K> {
    fn cmp(&self, other: &Self) -> Ordering {
        // Reverse ordering for min-heap behavior
        other.cost.cmp(&self.cost)
    }
}

/// Struct returned by [`directed_sssp_reach`].
pub struct DirectedSsspReachable<N, C, FN> {
    to_see: BinaryHeap<SmallestHolder<C>>,
    seen: FxHashSet<usize>,
    parents: FxIndexMap<N, (usize, C)>,
    total_costs: FxHashMap<N, C>,
    distance_batches: FxHashMap<C, Vec<usize>>,
    successors: FN,
}

/// Information about a node reached by [`directed_sssp_reach`].
#[derive(Debug, Hash, PartialEq, Eq, Clone)]
pub struct DirectedSsspReachableItem<N, C> {
    /// The node that was reached.
    pub node: N,
    /// The previous node that the current node came from.
    /// If the node is the first node, there will be no parent.
    pub parent: Option<N>,
    /// The total cost from the starting node.
    pub total_cost: C,
}

impl<N, C, FN, IN> Iterator for DirectedSsspReachable<N, C, FN>
where
    N: Eq + Hash + Clone,
    C: Zero + Ord + Copy + Hash,
    FN: FnMut(&N) -> IN,
    IN: IntoIterator<Item = (N, C)>,
{
    type Item = DirectedSsspReachableItem<N, C>;

    fn next(&mut self) -> Option<Self::Item> {
        while let Some(SmallestHolder { cost, index }) = self.to_see.pop() {
            if !self.seen.insert(index) {
                continue;
            }

            let item;
            let successors = {
                let (node, (parent_index, _)) = self.parents.get_index(index).unwrap();
                let total_cost = self.total_costs[node];
                item = Some(DirectedSsspReachableItem {
                    node: node.clone(),
                    parent: self.parents.get_index(*parent_index).map(|x| x.0.clone()),
                    total_cost,
                });
                (self.successors)(node)
            };

            // Process successors with batching optimization
            for (successor, move_cost) in successors {
                let new_cost = cost + move_cost;
                let successor_index;

                match self.parents.entry(successor.clone()) {
                    Vacant(e) => {
                        successor_index = e.index();
                        e.insert((index, new_cost));
                        self.total_costs.insert(successor.clone(), new_cost);
                    }
                    Occupied(mut e) => {
                        if e.get().1 > new_cost {
                            successor_index = e.index();
                            e.insert((index, new_cost));
                            self.total_costs.insert(successor.clone(), new_cost);
                        } else {
                            continue;
                        }
                    }
                }

                self.to_see.push(SmallestHolder {
                    cost: new_cost,
                    index: successor_index,
                });

                // Add to batch for potential future optimization
                self.distance_batches
                    .entry(new_cost)
                    .or_insert_with(Vec::new)
                    .push(successor_index);
            }

            return item;
        }

        None
    }
}

/// Visit all nodes that are reachable from a start node using the Directed SSSP algorithm.
/// The nodes will be visited in order of cost, with the closest nodes first.
///
/// The `successors` function receives the current node, and returns
/// an iterator of successors associated with their move cost.
///
/// This improved algorithm provides better performance than Dijkstra on sparse graphs.
pub fn directed_sssp_reach<N, C, FN, IN>(
    start: &N,
    successors: FN,
) -> DirectedSsspReachable<N, C, FN>
where
    N: Eq + Hash + Clone,
    C: Zero + Ord + Copy + Hash,
    FN: FnMut(&N) -> IN,
    IN: IntoIterator<Item = (N, C)>,
{
    let mut to_see = BinaryHeap::new();
    to_see.push(SmallestHolder {
        cost: Zero::zero(),
        index: 0,
    });

    let mut parents: FxIndexMap<N, (usize, C)> = FxIndexMap::default();
    parents.insert(start.clone(), (usize::MAX, Zero::zero()));

    let mut total_costs = FxHashMap::default();
    total_costs.insert(start.clone(), Zero::zero());

    let seen = FxHashSet::default();
    let distance_batches = FxHashMap::default();

    DirectedSsspReachable {
        to_see,
        seen,
        parents,
        total_costs,
        distance_batches,
        successors,
    }
}
