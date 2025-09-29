using namespace std;
int main(int argc, char* argv[]) {
    registerGen(argc, argv, 1);
    int n = opt<int>("n");
    int m = opt<int>("m", -1); // Default m = n - 1
    string type = opt<string>("type", "random");
    if (m == -1)
        m = n - 1;
    int max_edges = n * (n - 1) / 2;
    m = min(m, max_edges); // Maximum possible m
    m = max(m, n - 1); // Minimum possible m
    vector<pair<int, int>> edges;
    if (type == "chain") {
        // Generate a chain
        for (int i = 1; i < n; ++i) {
            edges.push_back({i, i + 1});
        }
        // Add additional edges if needed
        set<pair<int,int>> edge_set(edges.begin(), edges.end());
        while (edges.size() < m) {
            int u = rnd.next(1, n);
            int v = rnd.next(1, n);
            if (u == v) continue;
            auto p = minmax(u, v);
            if (edge_set.count(p)) continue;
            edge_set.insert(p);
            edges.push_back(p);
        }
    } else if (type == "star") {
        // Generate a star centered at node 1
        for (int i = 2; i <= n; ++i) {
            edges.push_back({1, i});
        }
        // Add additional edges if needed
        set<pair<int,int>> edge_set(edges.begin(), edges.end());
        while (edges.size() < m) {
            int u = rnd.next(2, n);
            int v = rnd.next(2, n);
            if (u == v) continue;
            auto p = minmax(u, v);
            if (edge_set.count(p)) continue;
            edge_set.insert(p);
            edges.push_back(p);
        }
    } else if (type == "complete") {
        // Generate complete graph
        if (m < max_edges) {
            fprintf(stderr, "Cannot generate complete graph with m = %d edges, max possible is %d\n", m, max_edges);
            return 1;
        }
        for (int i = 1; i <= n && edges.size() < m; ++i)
            for (int j = i + 1; j <= n && edges.size() < m; ++j) {
                edges.push_back({i, j});
            }
    } else if (type == "cycle") {
        // Generate a cycle
        for (int i = 1; i <= n; ++i) {
            edges.push_back({i, i % n + 1});
        }
        // Add additional edges if needed
        set<pair<int,int>> edge_set(edges.begin(), edges.end());
        while (edges.size() < m) {
            int u = rnd.next(1, n);
            int v = rnd.next(1, n);
            if (u == v || abs(u - v) == 1 || abs(u - v) == n - 1) continue;
            auto p = minmax(u, v);
            if (edge_set.count(p)) continue;
            edge_set.insert(p);
            edges.push_back(p);
        }
    } else if (type == "random") {
        // Generate a random connected graph
        // First, create a random tree
        vector<int> nodes(n);
        for (int i = 0; i < n; ++i)
            nodes[i] = i + 1;
        shuffle(nodes.begin(), nodes.end());
        for (int i = 1; i < n; ++i) {
            int u = nodes[i];
            int v = nodes[rnd.next(0, i - 1)];
            edges.push_back({u, v});
        }
        set<pair<int, int>> edge_set;
        for (auto e : edges)
            edge_set.insert(minmax(e.first, e.second));
        while (edges.size() < m) {
            int u = rnd.next(1, n);
            int v = rnd.next(1, n);
            if (u == v) continue;
            auto p = minmax(u, v);
            if (edge_set.count(p)) continue;
            edge_set.insert(p);
            edges.push_back({u, v});
        }
    } else if (type == "bridges") {
        // Generate graph with many bridges
        // A simple chain will have n - 1 bridges
        for (int i = 1; i < n; ++i) {
            edges.push_back({i, i + 1});
        }
        // Add additional edges to reach m
        set<pair<int,int>> edge_set(edges.begin(), edges.end());
        while (edges.size() < m) {
            int u = rnd.next(1, n);
            int v = rnd.next(1, n);
            if (abs(u - v) <= 1 || u == v) continue;
            auto p = minmax(u, v);
            if (edge_set.count(p)) continue;
            edge_set.insert(p);
            edges.push_back(p);
        }
    } else if (type == "no_bridges") {
        // Generate a 2-edge-connected graph (e.g., a cycle)
        // First, create a cycle
        for (int i = 1; i <= n; ++i) {
            edges.push_back({i, i % n + 1});
        }
        // Add additional edges if needed
        set<pair<int,int>> edge_set(edges.begin(), edges.end());
        while (edges.size() < m) {
            int u = rnd.next(1, n);
            int v = rnd.next(1, n);
            if (u == v || abs(u - v) == 1 || abs(u - v) == n - 1) continue;
            auto p = minmax(u, v);
            if (edge_set.count(p)) continue;
            edge_set.insert(p);
            edges.push_back(p);
        }
    } else {
        // Default to random connected graph
        // Similar to "random" type
    }
    // Output the graph
    printf("%d %d\n", n, m);
    shuffle(edges.begin(), edges.end());
    for (auto e : edges) {
        printf("%d %d\n", e.first, e.second);
    }
    return 0;
}