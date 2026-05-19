import os
import sys
import re
import threading
import tkinter as tk
from tkinter import messagebox, filedialog, ttk
from collections import Counter
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import fitz  # PyMuPDF
import networkx as nx
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

class KnowledgeGraph:
    def __init__(self, root):
        self.root = root
        self.root.title("PDF Miner & Knowledge Graph Visualizer")
        self.root.geometry("1400x800")
        
        self.all_data = []
        self.source_map = {}
        self.top_concepts = []
        self.pos = {}
        self.canvas = None
        self.current_focus = None
        
        self._setup_ui()# Initial draw with no data
        self.draw_graph(None)

    def _setup_ui(self):
        self.left_frame = tk.Frame(self.root, bg="white")
        self.left_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        self.right_frame = tk.Frame(self.root, width=450, bg="#1e1e2f", padx=20, pady=20)
        self.right_frame.pack(side=tk.RIGHT, fill=tk.Y)

        tk.Label(self.right_frame, text="KNOWLEDGE GRAPH VISUALIZER", bg="#1e1e2f", 
                 fg="#00e5ff", font=("Impact", 18)).pack(pady=10)
        
        # --- Parameter Section ---
        tk.Label(self.right_frame, text="MAX NODES SETTING", bg="#1e1e2f", fg="#888", font=("Arial", 8, "bold")).pack(anchor="w")
        self.density_slider = tk.Scale(self.right_frame, from_=5, to=100, orient=tk.HORIZONTAL, 
                                       bg="#1e1e2f", fg="#00e5ff", highlightthickness=0, troughcolor="#2d2d44")
        self.density_slider.set(15) 
        self.density_slider.pack(fill=tk.X, pady=(0, 15))

        # Search Box
        self.query_entry = tk.Entry(self.right_frame, font=("Segoe UI", 12), bg="#2d2d44", fg="white", insertbackground="white")
        self.query_entry.pack(fill=tk.X, pady=5)
        self.query_entry.bind('<Return>', lambda e: self.answer_question())

        # Action Buttons
        btn_opts = {"font": ("Arial", 9, "bold"), "fg": "white", "pady": 5}
        tk.Button(self.right_frame, text="MINE FOLDER", command=self.open_folder_dialog, bg="#6200ea", **btn_opts).pack(fill=tk.X, pady=2)
        tk.Button(self.right_frame, text="REFRESH GRAPH", command=self.threaded_refresh, bg="#0078d4", **btn_opts).pack(fill=tk.X, pady=2)
        tk.Button(self.right_frame, text="EXPORT REPORT TO HTML", command=self.export_html_report, bg="#33334d", **btn_opts).pack(fill=tk.X, pady=2)

        # Analysis Terminal
        self.response_text = tk.Text(self.right_frame, height=22, bg="#0d0d17", fg="#00ff41", 
                                     font=("Consolas", 10), state=tk.DISABLED, wrap=tk.WORD, padx=10, pady=10)
        self.response_text.pack(fill=tk.X, pady=10)

        # Progress UI
        self.progress_label = tk.Label(self.right_frame, text="System Standby", bg="#1e1e2f", fg="#888")
        self.progress_label.pack()
        self.progress = ttk.Progressbar(self.right_frame, mode='determinate')
        self.progress.pack(fill=tk.X, pady=5)

    # --- Threaded Operations ---

    def open_folder_dialog(self):
        folder = filedialog.askdirectory()
        if not folder: return

        def process_thread():
            files = [f for f in os.listdir(folder) if f.lower().endswith('.pdf')]
            if not files: return
            
            self.all_data = []
            self.progress['maximum'] = len(files) * 2
            
            # Phase 1: Mining
            for i, f in enumerate(files):
                self.progress_label.config(text=f"Mining: {f[:20]}...")
                self.progress['value'] = i + 1
                try:
                    doc = fitz.open(os.path.join(folder, f))
                    # Adaptive sampling for large libraries
                    pages = doc.page_count if len(files) < 100 else 8
                    text = " ".join([doc[p].get_text() for p in range(pages)])
                    self.all_data.append((f, text))
                    doc.close()
                except: continue
                self.root.update_idletasks()

            # Phase 2: Mapping
            self.progress_label.config(text="Building Global Index...")
            self.build_comprehensive_index()
            
            self.root.after(0, self.finalize_mining)

        threading.Thread(target=process_thread, daemon=True).start()

    def threaded_refresh(self):
        """Triggers an indeterminate pulse while re-calculating nodes on the main thread."""
        if not self.all_data: return
        
        self.progress['mode'] = 'indeterminate'
        self.progress.start(10)
        self.progress_label.config(text="Optimizing Neural Layout...")
        
        # We give the UI a tiny moment to start the animation before drawing
        self.root.after(100, self.finalize_refresh)

    def finalize_mining(self):
        self.draw_graph(None)
        self.progress_label.config(text="Progress Complete.")
        self.progress['value'] = 0

    def finalize_refresh(self):
        """Redraws the graph and stops the pulsing bar."""
        self.draw_graph(self.current_focus)
        self.progress.stop()
        self.progress['mode'] = 'determinate'
        self.progress['value'] = 0
        self.progress_label.config(text="Graph Synchronized.")

    # --- Core Logic ---

    def build_comprehensive_index(self):
        full_text = " ".join([d[1] for d in self.all_data]).lower()
        words = re.findall(r'\b[A-Za-z]{4,}\b', full_text)
        
        density = self.density_slider.get()
        self.top_concepts = [w for w, c in Counter(words).most_common(density)]
        
        # Progress bar mapping
        start_val = self.progress['value']
        for i, word in enumerate(self.top_concepts):
            self.source_map[word] = [d[0] for d in self.all_data if word in d[1].lower()]
            self.progress['value'] = start_val + (i / len(self.top_concepts) * (self.progress['maximum']/2))
            self.root.update_idletasks()

    def draw_graph(self, focus_node):
        plt.close('all')
        if self.canvas:
            self.canvas.get_tk_widget().destroy()
        
        # High-res figure for crisp text
        fig, ax = plt.subplots(figsize=(12, 12), facecolor='white', dpi=100)
        G = nx.Graph()

        if self.all_data:
            full_text = " ".join([d[1] for d in self.all_data]).lower()
            sentences = re.split(r'[.!?\n]', full_text)
            target = str(focus_node).lower() if focus_node else None
            self.current_focus = target
            limit = self.density_slider.get()
            
            # 1. IDENTIFY NODES AND STRENGTH
            if target and target in full_text:
                neighbor_counts = Counter()
                for s in sentences:
                    if target in s:
                        found = re.findall(r'\b[A-Za-z]{5,}\b', s)
                        for f in found:
                            if f != target: neighbor_counts[f] += 1
                active_nodes = [target] + [w for w, c in neighbor_counts.most_common(limit)]
            else:
                active_nodes = self.top_concepts[:limit]

            # Calculate frequency "Strength" for every node
            node_strengths = {n: full_text.count(n.lower()) for n in active_nodes}
            max_strength = max(node_strengths.values()) if node_strengths else 1
            min_strength = min(node_strengths.values()) if node_strengths else 0

            # 2. CREATE PROFESSIONAL COLOR GRADIENT (Viridis or Plasma)
            # Higher frequency = Brighter Cyan/Yellow | Lower frequency = Deep Purple/Blue
            cmap = plt.cm.plasma 
            norm = mcolors.Normalize(vmin=min_strength, vmax=max_strength)

            for i, w1 in enumerate(active_nodes):
                for w2 in active_nodes[i+1:]:
                    co_occ = sum(1 for s in sentences if w1 in s and w2 in s)
                    if co_occ >= 1:
                        G.add_edge(w1.capitalize(), w2.capitalize(), weight=co_occ)
            
            for node in active_nodes:
                G.add_node(node.capitalize())

            if G.nodes():
                num_n = len(G.nodes())
                self.pos = nx.spring_layout(G, k=2.5/np.sqrt(num_n) if num_n > 0 else 1, iterations=100)
                
                # Visual Settings
                node_size = 150
                font_size = 10 if num_n < 30 else 8
                
                # Draw subtle background edges
                nx.draw_networkx_edges(G, self.pos, edge_color='#f0f0f0', alpha=0.5, ax=ax)
                
                # 3. DRAW NODES WITH STRENGTH COLORS
                node_colors = [cmap(norm(node_strengths[n.lower()])) for n in G.nodes()]
                nx.draw_networkx_nodes(G, self.pos, node_size=node_size, node_color=node_colors, 
                                       edgecolors='white', linewidths=1.5, ax=ax)
                
                # 4. DRAW LABELS WITH STRENGTH COLORS
                # Offset labels above the nodes
                label_pos = {k: [v[0], v[1] + 0.04] for k, v in self.pos.items()}
                descriptions = nx.draw_networkx_labels(G, label_pos, font_size=font_size, 
                                                      font_family='sans-serif', font_weight='bold',
                                                      ax=ax)
                
                for node_name, text_obj in descriptions.items():
                    # Get the strength color for this specific word
                    strength = node_strengths[node_name.lower()]
                    text_color = cmap(norm(strength))
                    
                    # Highlight Focus Node specifically
                    if node_name.lower() == target:
                        text_obj.set_color('#00e5ff') # Neon Cyan for focus
                        text_obj.set_bbox(dict(facecolor='#0d1117', alpha=0.9, edgecolor='#00e5ff', pad=2))
                    else:
                        # Professional Heat-map color for the word itself
                        text_obj.set_color(text_color)
                        text_obj.set_bbox(dict(facecolor='white', alpha=0.8, edgecolor='none', pad=1))
                    
                    text_obj.set_clip_on(False)

        ax.set_axis_off()
        self.canvas = FigureCanvasTkAgg(fig, master=self.left_frame)
        self.canvas.draw()
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        def on_click(event):
            if event.inaxes != ax: return
            for node, (x, y) in self.pos.items():
                if abs(x - event.xdata) < 0.05 and abs(y - event.ydata) < 0.05:
                    self.update_info(node.lower())
                    break
        fig.canvas.mpl_connect('button_press_event', on_click)

    def update_info(self, concept):
        """Pushes data to the terminal and pivots the graph."""
        full_text = " ".join([d[1] for d in self.all_data]).lower()
        sentences = re.split(r'[.!?\n]', full_text)
        occ = [s.strip() for s in sentences if concept in s and len(s) > 15]
        sources = self.source_map.get(concept, [])
        
        self.response_text.config(state=tk.NORMAL)
        self.response_text.delete('1.0', tk.END)
        
        res = f"> REPORT: {concept.upper()}\n{'='*30}\n"
        res += f"MENTIONS: {len(occ)}\nSOURCES:  {len(sources)}\n\n"
        res += "RAW CONTEXT STREAM:\n" + "-"*20 + "\n"
        res += "\n\n".join([f"• ...{m}..." for m in occ[:10]])
        
        self.response_text.insert(tk.END, res)
        self.response_text.config(state=tk.DISABLED)
        self.draw_graph(concept)

    def export_html_report(self):
        if not hasattr(self, 'pos') or not self.pos:
            messagebox.showwarning("Export", "No active graph data to export.")
            return

        path = filedialog.asksaveasfilename(defaultextension=".html", title="Export Intelligence Dossier")
        if not path: return
        
        # Identify the active nodes and the current focal point
        active_nodes = sorted([n.lower() for n in self.pos.keys()])
        focus_term = str(self.current_focus).lower() if self.current_focus else "Global Overview"
        
        full_text = " ".join([d[1] for d in self.all_data]).lower()
        sentences = re.split(r'[.!?\n]', full_text)
        
        # Build Navigation
        nav_pills = "".join([f"<a href='#card-{w}' class='nav-pill {'active-pill' if w == focus_term else ''}'>{w.upper()}</a>" for w in active_nodes])
        
        # Build Knowledge Cards
        cards_html = ""
        for word in active_nodes:
            is_focus = (word == focus_term)
            word_sentences = [s.strip() for s in sentences if word in s and len(s) > 15]
            snippets = "".join([f"<li>{s}</li>" for s in word_sentences[:10]])
            source_list = sorted(self.source_map.get(word, []))
            tags = "".join([f"<span class='tag'>{s}</span>" for s in source_list])
            
            # Highlight the selection card with a special class and badge
            focus_class = "focus-card" if is_focus else ""
            focus_badge = "<span class='focus-badge'>FOCUS</span>" if is_focus else ""
            
            cards_html += f"""
            <div class='card {focus_class}' id='card-{word}' data-search='{word}'>
                <div class='card-header'>
                    <div style='display:flex; justify-content:space-between; align-items:center;'>
                        <span class='concept-title'>{word.upper()}</span>
                        {focus_badge}
                    </div>
                    <div class='stats-row'>
                        <span class='stat-badge'>EXTRACTS: {len(word_sentences)}</span>
                        <span class='stat-badge blue'>SOURCES: {len(source_list)}</span>
                    </div>
                </div>
                <div class='card-body'>
                    <div class='section-label'>Contributing Sources</div>
                    <div class='tag-container'>{tags}</div>
                    <div class='section-label'>Intelligence Fragments</div>
                    <ul class='snippet-list'>{snippets}</ul>
                </div>
            </div>
            """

        html_template = f"""
        <!DOCTYPE html>
        <html lang="en">
        <head>
            <meta charset="UTF-8">
            <meta name="viewport" content="width=device-width, initial-scale=1.0">
            <title>Intelligence Report | {focus_term.upper()}</title>
            <style>
                :root {{ --bg: #05070a; --card-bg: #0d1117; --accent: #00e5ff; --text: #e6edf3; --border: #30363d; --secondary: #8b949e; --focus: #7cfc00; }}
                body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif; background: var(--bg); color: var(--text); margin: 0; scroll-behavior: smooth; }}
                
                .top-bar {{ position: sticky; top: 0; background: rgba(5, 7, 10, 0.85); backdrop-filter: blur(12px); border-bottom: 1px solid var(--border); padding: 15px 40px; z-index: 1000; display: flex; justify-content: space-between; align-items: center; }}
                .brand {{ font-weight: 900; font-size: 1.2em; color: var(--accent); letter-spacing: -0.5px; }}
                .search-box {{ background: #161b22; border: 1px solid var(--border); border-radius: 6px; padding: 8px 15px; color: white; width: 250px; outline: none; }}

                .dashboard {{ padding: 40px; background: linear-gradient(180deg, #0d1117 0%, var(--bg) 100%); border-bottom: 1px solid var(--border); }}
                .focus-indicator {{ display: inline-block; padding: 5px 15px; background: rgba(0, 229, 255, 0.1); border: 1px solid var(--accent); border-radius: 4px; color: var(--accent); font-weight: bold; margin-bottom: 10px; font-size: 0.8em; }}
                
                .metrics {{ display: flex; gap: 30px; margin-top: 20px; }}
                .metric-item {{ border-left: 2px solid var(--border); padding-left: 15px; }}
                .metric-item.highlighted {{ border-left-color: var(--accent); }}
                .metric-value {{ font-size: 1.8em; font-weight: bold; display: block; }}
                .metric-label {{ font-size: 0.7em; color: var(--secondary); text-transform: uppercase; letter-spacing: 1px; }}

                .nav-container {{ padding: 20px 40px; display: flex; flex-wrap: wrap; gap: 8px; border-bottom: 1px solid var(--border); background: #080a0d; }}
                .nav-pill {{ background: #161b22; border: 1px solid var(--border); color: var(--secondary); padding: 4px 12px; border-radius: 4px; font-size: 0.75em; text-decoration: none; }}
                .nav-pill.active-pill {{ border-color: var(--accent); color: var(--accent); background: rgba(0, 229, 255, 0.05); }}

                .content {{ padding: 40px; display: grid; grid-template-columns: repeat(auto-fill, minmax(480px, 1fr)); gap: 30px; }}
                .card {{ background: var(--card-bg); border: 1px solid var(--border); border-radius: 12px; transition: 0.3s; }}
                .focus-card {{ border: 2px solid var(--accent) !important; box-shadow: 0 0 30px rgba(0, 229, 255, 0.15); transform: scale(1.02); z-index: 10; }}
                .focus-badge {{ background: var(--accent); color: #000; font-size: 0.6em; font-weight: 900; padding: 2px 8px; border-radius: 4px; }}
                
                .card-header {{ padding: 25px; border-bottom: 1px solid var(--border); }}
                .concept-title {{ font-size: 1.4em; font-weight: 800; color: white; }}
                .stats-row {{ display: flex; gap: 10px; margin-top: 15px; }}
                .stat-badge {{ font-size: 0.65em; font-weight: bold; padding: 2px 8px; border-radius: 4px; border: 1px solid #238636; color: #3fb950; }}
                .stat-badge.blue {{ border-color: #1f6feb; color: #58a6ff; }}
                
                .card-body {{ padding: 25px; }}
                .tag-container {{ display: flex; flex-wrap: wrap; gap: 5px; margin: 10px 0 25px 0; max-height: 80px; overflow-y: auto; }}
                .tag {{ font-size: 0.6em; background: #21262d; border: 1px solid var(--border); padding: 2px 6px; border-radius: 3px; color: var(--secondary); }}
                .section-label {{ font-size: 0.7em; font-weight: bold; color: var(--accent); text-transform: uppercase; margin-bottom: 10px; }}
                .snippet-list {{ list-style: none; padding: 0; margin: 0; font-size: 0.85em; color: #8b949e; }}
                .snippet-list li {{ margin-bottom: 12px; padding-bottom: 12px; border-bottom: 1px solid #21262d; }}

                footer {{ padding: 60px; text-align: center; color: var(--secondary); font-size: 0.8em; border-top: 1px solid var(--border); }}
            </style>
        </head>
        <body>
            <div class="top-bar">
                <div class="brand">KNOWLEDGE VISUALIZER PRO</div>
                <input type="text" id="search" class="search-box" placeholder="Search report content...">
            </div>

            <div class="dashboard">
                <div class="focus-indicator">TARGET: {focus_term.upper()}</div>
                <h1>Analysis Intelligence Dossier</h1>
                <div class="metrics">
                    <div class="metric-item highlighted">
                        <span class="metric-value">{len(active_nodes)}</span>
                        <span class="metric-label">Mapped Nodes</span>
                    </div>
                    <div class="metric-item">
                        <span class="metric-value">{len(self.all_data)}</span>
                        <span class="metric-label">Processed PDFs</span>
                    </div>
                </div>
            </div>

            <div class="nav-container">
                {nav_pills}
            </div>

            <div class="content" id="cardGrid">
                {cards_html}
            </div>

            <footer>
                Generated {os.path.basename(path)} &bull; Forensic Neural Mapping
            </footer>

            <script>
                document.getElementById('search').addEventListener('input', function(e) {{
                    const term = e.target.value.toLowerCase();
                    document.querySelectorAll('.card').forEach(card => {{
                        card.style.display = card.getAttribute('data-search').includes(term) ? 'block' : 'none';
                    }});
                }});
            </script>
        </body>
        </html>
        """
        with open(path, "w", encoding="utf-8") as f:
            f.write(html_template)
        messagebox.showinfo("Export Successful", f"Dossier exported with focus on: {focus_term.upper()}")

    def answer_question(self):
        q = self.query_entry.get().strip()
        if q: self.update_info(q)
        self.query_entry.delete(0, tk.END)

    def on_closing(self):
        plt.close('all')
        self.root.destroy()

if __name__ == "__main__":
    root = tk.Tk()
    app = KnowledgeGraph(root)
    root.protocol("WM_DELETE_WINDOW", app.on_closing)
    root.mainloop()