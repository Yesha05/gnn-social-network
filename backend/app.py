"""
Flask API Server for GNN Social Network Analysis
"""
from flask import Flask, jsonify
from flask_cors import CORS
import sys
import os
sys.path.insert(0, os.path.dirname(__file__))
from gnn_core import run_full_analysis

app = Flask(__name__)
CORS(app)

_cache = None

def get_data():
    global _cache
    if _cache is None:
        _cache = run_full_analysis()
    return _cache

@app.route('/api/analysis', methods=['GET'])
def full_analysis():
    return jsonify(get_data())

@app.route('/api/nodes', methods=['GET'])
def nodes():
    return jsonify(get_data()["nodes"])

@app.route('/api/edges', methods=['GET'])
def edges():
    return jsonify(get_data()["edges"])

@app.route('/api/matrices', methods=['GET'])
def matrices():
    return jsonify(get_data()["matrices"])

@app.route('/api/embeddings', methods=['GET'])
def embeddings():
    return jsonify(get_data()["embeddings"])

@app.route('/api/computational-graph', methods=['GET'])
def comp_graph():
    return jsonify(get_data()["computational_graph"])

@app.route('/api/stats', methods=['GET'])
def stats():
    return jsonify(get_data()["stats"])

if __name__ == '__main__':
    app.run(debug=True, port=5000)
