import numpy as np
import requests

from hierarchical_retrieval.core import scene_evidence as evidence


def test_nearby_scene_needs_two_disjoint_cues_and_a_unique_joint_lead(monkeypatch):
    first = "小林笑着收起了书。"
    second = "小王轻笑了一声，将围巾放在一旁。"
    rows = [("6",0,first), ("6",5,second), ("7",0,"她轻笑着把围巾放在柜子上。")]
    matrix = np.array([[.71,.50],[.70,.60],[.90,.92]])
    parts = [(rows,matrix)]
    leader = (.71,(0,"6"),0,first)
    query = np.array([1,0])
    def choose(task):
        return evidence._within_chapter_line(parts,leader,query,"轻笑着整理围巾",task,"local","test")
    monkeypatch.setattr(evidence,"_query_vector",lambda *args:np.array([0,1]))
    assert choose("还要指出放在了哪里。") == second
    assert choose("轻笑的是哪个人。") == first
    matrix[1,1] = matrix[0,1]
    assert choose("还要指出放在了哪里。") == first
    matrix[1,0] = .60
    matrix[1,1] = .95
    assert choose("还要指出放在了哪里。") == first
    matrix[1,0] = .70
    def offline(*args):
        raise requests.Timeout()
    monkeypatch.setattr(evidence,"_query_vector",offline)
    assert choose("还要指出放在了哪里。") == first
