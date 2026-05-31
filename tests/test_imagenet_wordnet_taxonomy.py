import json

import data.imagenet_wordnet_taxonomy as taxonomy_module  #update
from data.imagenet_wordnet_taxonomy import (
    build_depth_cut_taxonomy,
    class_order_audit_from_imagenet_root,
    load_wnid_order,
    taxonomy_quality_summary,
    validate_taxonomy_coverage,
)


class FakeSynset:  #add
    def __init__(self, name, offset, definition=""):
        self._name = name
        self._offset = offset
        self._definition = definition or name
        self.paths = []

    def name(self):
        return self._name

    def offset(self):
        return self._offset

    def definition(self):
        return self._definition

    def hypernym_paths(self):
        return self.paths


# def fake_resolver_factory():  #add
def fake_synset_lookup_factory():  #update
    entity = FakeSynset("entity.n.01", 1740)
    physical = FakeSynset("physical_entity.n.01", 1930)
    animal = FakeSynset("animal.n.01", 1530)
    organism = FakeSynset("organism.n.01", 4475)
    artifact = FakeSynset("artifact.n.01", 357520)
    dog = FakeSynset("dog.n.01", 2084071)
    cat = FakeSynset("cat.n.01", 2121620)
    car = FakeSynset("car.n.01", 2958343)
    truck = FakeSynset("truck.n.01", 4490000)
    dog.paths = [[entity, physical, organism, animal, dog]]
    cat.paths = [[entity, physical, organism, animal, cat]]
    car.paths = [[entity, physical, artifact, car]]
    truck.paths = [[entity, physical, artifact, truck]]
    return {
        "n02084071": dog,
        "n02121620": cat,
        "n02958343": car,
        "n04490000": truck,
    }.get


def test_depth_cut_taxonomy_covers_classes_and_has_consistent_count(monkeypatch):  #update
    wnids = ["n02084071", "n02121620", "n02958343", "n04490000"]
    monkeypatch.setattr(taxonomy_module, "resolve_wnid_with_nltk", fake_synset_lookup_factory())  #update
    taxonomy = build_depth_cut_taxonomy(
        wnids,
        depth=2,
        path_strategy="canonical",
        class_index_wnids=wnids,
        fine_id_order_source="test",
        # resolver=fake_resolver_factory(),
    )

    assert taxonomy["taxonomy_name"] == "imagenet_wordnet_depth2_longest"
    assert taxonomy["num_fine_classes"] == 4
    assert sorted(int(k) for k in taxonomy["fine_to_super"]) == [0, 1, 2, 3]
    assert taxonomy["num_superclasses"] == len(set(taxonomy["fine_to_super"].values()))
    assert validate_taxonomy_coverage(taxonomy)["is_complete"]
    assert taxonomy["audit"]["order_status"] == "OK"
    assert "force_split" not in json.dumps(taxonomy)
    assert "MAX_CLUSTER_SIZE" not in json.dumps(taxonomy)


def test_class_order_audit_reports_verified_and_mismatch(tmp_path, monkeypatch):  #update
    wnids = ["n02084071", "n02121620", "n02958343", "n04490000"]
    monkeypatch.setattr(taxonomy_module, "resolve_wnid_with_nltk", fake_synset_lookup_factory())  #update
    taxonomy = build_depth_cut_taxonomy(
        wnids,
        depth=2,
        path_strategy="canonical",
        fine_id_order_source="test",
        # resolver=fake_resolver_factory(),
    )
    train = tmp_path / "train"
    for wnid in wnids:
        (train / wnid).mkdir(parents=True)

    audit = class_order_audit_from_imagenet_root(tmp_path, taxonomy)
    assert audit["class_order_status"] == "VERIFIED"

    (train / wnids[-1]).rename(train / "n99999999")
    mismatch = class_order_audit_from_imagenet_root(tmp_path, taxonomy)
    assert mismatch["class_order_status"] == "MISMATCH"


def test_load_wnid_order_can_use_explicit_file(tmp_path):  #add
    wnids_file = tmp_path / "wnids.txt"
    wnids_file.write_text("n02084071\nn02121620\n")

    order = load_wnid_order(tmp_path / "missing_imagenet", wnids_file)

    assert order.wnids == ["n02084071", "n02121620"]
    assert order.source == "wnids_file"


def test_taxonomy_quality_summary_reports_largest_group_coverage(monkeypatch):  #update
    monkeypatch.setattr(taxonomy_module, "resolve_wnid_with_nltk", fake_synset_lookup_factory())  #update
    taxonomy = build_depth_cut_taxonomy(
        ["n02084071", "n02121620", "n02958343", "n04490000"],
        depth=2,
        path_strategy="canonical",
        # resolver=fake_resolver_factory(),
    )

    summary = taxonomy_quality_summary(taxonomy)

    assert summary["num_fine_classes"] == 4
    assert summary["largest_1_coverage"] == 0.5
