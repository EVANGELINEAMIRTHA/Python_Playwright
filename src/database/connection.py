from pathlib import Path

from sqlalchemy import Engine, create_engine, event, inspect
from sqlalchemy.engine import URL
from sqlalchemy.orm import Session, sessionmaker

from src.database.models import (
    Base,
    DiscoveryScanRecord,
    QuarantinedListingRecord,
    QuarantineEvent,
)

DEFAULT_DATABASE = Path(__file__).resolve().parents[2] / "data" / "careerpilot.sqlite3"


def create_database(path: Path = DEFAULT_DATABASE) -> sessionmaker[Session]:
    path.parent.mkdir(parents=True, exist_ok=True)
    engine = create_engine(
        URL.create("sqlite", database=str(path.resolve())),
        connect_args={"timeout": 30},
    )

    @event.listens_for(engine, "connect")
    def enable_foreign_keys(dbapi_connection, connection_record) -> None:
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    initialize_database(engine)
    return sessionmaker(engine, expire_on_commit=False)


def initialize_database(engine: Engine) -> None:
    with engine.begin() as connection:
        version = connection.exec_driver_sql("PRAGMA user_version").scalar_one()
        if version not in (0, 1, 2, 3, 4):
            raise RuntimeError(f"Unsupported database schema version: {version}")
        if version == 0 and inspect(connection).get_table_names():
            raise RuntimeError(
                "Refusing to initialize an existing unversioned database"
            )
        if version == 0:
            Base.metadata.create_all(connection)
            connection.exec_driver_sql("PRAGMA user_version=4")
        else:
            if version in (1, 2, 3):
                connection.exec_driver_sql("BEGIN IMMEDIATE")
                if version == 1:
                    connection.exec_driver_sql(
                        "ALTER TABLE jobs ADD COLUMN vacancy_state "
                        "VARCHAR NOT NULL DEFAULT 'unknown'"
                    )
                    connection.exec_driver_sql(
                        "ALTER TABLE jobs ADD COLUMN last_seen_at VARCHAR"
                    )
                    connection.exec_driver_sql(
                        "ALTER TABLE applications ADD COLUMN "
                        "approved_cover_letter_required BOOLEAN"
                    )
                Base.metadata.create_all(
                    connection,
                    tables=[
                        Base.metadata.tables[model.__tablename__]
                        for model in (
                            DiscoveryScanRecord,
                            QuarantinedListingRecord,
                            QuarantineEvent,
                        )
                    ],
                )
                connection.exec_driver_sql("PRAGMA user_version=4")
            else:
                Base.metadata.create_all(connection)
