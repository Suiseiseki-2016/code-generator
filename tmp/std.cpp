#include <bits/stdc++.h>
using namespace std;
const int N = 3e5 + 1;
vector<int> g[N], adj[N];
stack<int> st;
int num[N], low[N];
int vis[N], cnt = 0;
bool in[N];
void dfs(int u, int p) {
  num[u] = low[u] = ++cnt;
  st.push(u);
  in[u] = 1;
  for (int v : g[u]) {
    if (v == p) continue;
    if (!num[v]) {
      dfs(v, u);
      low[u] = min(low[u], low[v]);
    } else if (in[v])
      low[u] = min(low[u], num[v]);
  }
  if (low[u] == num[u]) {
    int v;
    do {
      v = st.top();
      st.pop();
      low[v] = low[u];
      in[v] = 0;
    } while (v != u);
  }
}
int n, m, R;
int h[N];
void calc(int u, int p) {
  if (h[R] < h[u]) R = u;
  for (int v : adj[u]) {
    if (v == p) continue;
    h[v] = h[u] + 1;
    calc(v, u);
  }
}
int main() {
  ios_base::sync_with_stdio(false);
  cin.tie(0);
  cin >> n >> m;
  while (m--) {
    int x, y;
    cin >> x >> y;
    g[x].push_back(y);
    g[y].push_back(x);
  }
  dfs(1, 1);
  for (int i = 1; i <= n; ++i)
    for (int u : g[i]) {
      if (low[u] == low[i]) continue;
      adj[low[i]].push_back(low[u]);
    }
  calc(1, 1);
  h[R] = 0;
  calc(R, R);
  cout << h[R] << endl;
}
