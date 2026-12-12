from __future__ import annotations

import uuid
from typing import Any

from sqlalchemy import asc, select, update
from sqlalchemy.orm import Session

from backend.app.db.models import Cluster, Customer, CustomerSegment, SegmentationRun


def save_segmentation_run(
    db: Session,
    *,
    k: int,
    features: list[str],
    silhouette: float,
    artifact_path: str,
    profiles: list[dict[str, Any]],
    assignments: list[dict[str, Any]],
) -> tuple[SegmentationRun, list[Cluster]]:
    """Persist a new active segmentation run, its clusters, and customer assignments."""
    db.execute(update(SegmentationRun).values(is_active=False))

    run = SegmentationRun(
        k=k,
        features=features,
        silhouette=silhouette,
        artifact_path=artifact_path,
        is_active=True,
    )
    db.add(run)
    db.flush()

    clusters_by_no: dict[int, Cluster] = {}
    created_clusters: list[Cluster] = []
    for prof in profiles:
        c_no = int(prof["cluster_no"])
        cluster = Cluster(
            run_id=run.id,
            cluster_no=c_no,
            name=str(prof.get("default_name", f"Cluster {c_no + 1}")),
            profile=prof,
        )
        db.add(cluster)
        clusters_by_no[c_no] = cluster
        created_clusters.append(cluster)

    db.flush()

    chunk_size = 500
    for start in range(0, len(assignments), chunk_size):
        chunk = assignments[start : start + chunk_size]
        objs = [
            CustomerSegment(
                run_id=run.id,
                customer_id=str(row["customer_id"]),
                cluster_id=clusters_by_no[int(row["cluster_no"])].id,
            )
            for row in chunk
            if int(row["cluster_no"]) in clusters_by_no
        ]
        db.add_all(objs)

    db.commit()
    db.refresh(run)
    for cl in created_clusters:
        db.refresh(cl)
    return run, created_clusters


def get_active_run(db: Session) -> SegmentationRun | None:
    """Return the active segmentation run, or None if clustering has not been run."""
    return db.scalar(select(SegmentationRun).where(SegmentationRun.is_active.is_(True)))


def get_clusters_for_run(db: Session, run_id: uuid.UUID) -> list[Cluster]:
    """Return ordered clusters for a segmentation run."""
    return list(
        db.scalars(
            select(Cluster)
            .where(Cluster.run_id == run_id)
            .order_by(asc(Cluster.cluster_no))
        ).all()
    )


def rename_cluster(db: Session, cluster_id: uuid.UUID, new_name: str) -> Cluster | None:
    """Update a cluster's display name."""
    cluster = db.get(Cluster, cluster_id)
    if cluster is None:
        return None
    cluster.name = new_name.strip()
    db.commit()
    db.refresh(cluster)
    return cluster


def get_customer_segment_detail(
    db: Session,
    run_id: uuid.UUID,
    customer_id: str,
) -> tuple[CustomerSegment, Cluster, Customer] | None:
    """Fetch a customer's cluster assignment and profile for a segmentation run."""
    stmt = (
        select(CustomerSegment, Cluster, Customer)
        .join(Cluster, CustomerSegment.cluster_id == Cluster.id)
        .join(Customer, CustomerSegment.customer_id == Customer.customer_id)
        .where(
            CustomerSegment.run_id == run_id,
            CustomerSegment.customer_id == customer_id,
        )
    )
    row = db.execute(stmt).first()
    if row is None:
        return None
    return row[0], row[1], row[2]


def get_segmented_customers(
    db: Session,
    run_id: uuid.UUID,
    *,
    cluster_no: int | None = None,
    contract: str | None = None,
    internet_service: str | None = None,
) -> list[dict[str, Any]]:
    """Query segmented customers joined with cluster metadata and optional filters."""
    stmt = (
        select(
            Customer.customer_id,
            Customer.tenure,
            Customer.contract,
            Customer.internet_service,
            Customer.payment_method,
            Customer.monthly_charges,
            Customer.total_charges,
            Customer.churn,
            Cluster.cluster_no,
            Cluster.name.label("cluster_name"),
        )
        .join(CustomerSegment, Customer.customer_id == CustomerSegment.customer_id)
        .join(Cluster, CustomerSegment.cluster_id == Cluster.id)
        .where(CustomerSegment.run_id == run_id)
    )
    if cluster_no is not None:
        stmt = stmt.where(Cluster.cluster_no == cluster_no)
    if contract:
        stmt = stmt.where(Customer.contract == contract)
    if internet_service:
        stmt = stmt.where(Customer.internet_service == internet_service)

    stmt = stmt.order_by(asc(Customer.customer_id))
    rows = db.execute(stmt).all()
    return [
        {
            "customer_id": r.customer_id,
            "tenure": int(r.tenure),
            "contract": r.contract,
            "internet_service": r.internet_service,
            "payment_method": r.payment_method,
            "monthly_charges": float(r.monthly_charges),
            "total_charges": float(r.total_charges) if r.total_charges is not None else None,
            "churn": r.churn,
            "cluster_no": int(r.cluster_no),
            "cluster_name": r.cluster_name,
        }
        for r in rows
    ]
