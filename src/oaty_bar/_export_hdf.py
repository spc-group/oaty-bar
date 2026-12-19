import asyncio
import datetime as dt
import json
import logging
import re
from collections.abc import Mapping, Sequence
from io import BytesIO
from pathlib import Path
from typing import IO, Any

import h5py
import numpy as np
from prefect import task
from prefect.artifacts import create_link_artifact
from prefect.concurrency.asyncio import rate_limit
from prefect.logging import get_run_logger
from tiled.client.container import Container
from tiled.queries import Eq
from tiled.server.schemas import DataSource
from tiled.utils import SerializationError

log = logging.getLogger("oaty-bar")


def nxgroup(
    parent: h5py.Group, name: str, nx_class: str | None = None, exist_ok: bool = True
) -> h5py.Group:
    if name in parent and exist_ok:
        return parent[name]
    # Need to create a new group
    group = parent.create_group(name)
    if nx_class is not None:
        group.attrs["NX_class"] = nx_class
    return group


def nxentry(parent: h5py.Group, name: str) -> h5py.Group:
    if name in parent.keys():
        return parent[name]
    else:
        return nxgroup(parent=parent, name=name, nx_class="NXentry")


def nxdata(parent: h5py.Group, name: str) -> h5py.Group:
    return nxgroup(parent=parent, name=name, nx_class="NXdata")


def nxinstrument(parent: h5py.Group, name: str) -> h5py.Group:
    return nxgroup(parent=parent, name=name, nx_class="NXinstrument")


def nxnote(parent: h5py.Group, name: str, exist_ok: bool = True) -> h5py.Group:
    return nxgroup(parent=parent, name=name, nx_class="NXnote", exist_ok=exist_ok)


def nxfield(
    parent: h5py.Group,
    name: str,
    value=None,
    shape=None,
    dtype=None,
    compression=None,
    chunks=None,
) -> h5py.Dataset:
    if name in parent.keys():
        del parent[name]
    field = parent.require_dataset(
        name,
        data=value,
        shape=shape,
        dtype=dtype,
        compression=compression,
        chunks=chunks,
    )
    return field


def nxlink(
    parent: h5py.Group,
    name: str,
    target: h5py.Group | str,
    soft=False,
):
    """Create a link between datasets within the same file."""
    if name in parent.keys():
        del parent[name]
    if soft:
        target_name = target
        link = h5py.SoftLink(target_name)
    else:
        target_name = getattr(target, "name", target)
        link = target
    parent[name] = link
    # Add metadata attrs
    try:
        parent[name].attrs["target"] = target_name
    except KeyError:
        # Most likely this is a soft link to an open dataset, but in
        # case it's not…
        if not soft:
            raise


def nxexternallink(
    parent: h5py.Group, name: str, target: str | Sequence[str], filepath: Path
):
    """Create a link between a dataset in an external file."""
    other_file = str(filepath.resolve().expanduser())
    if not isinstance(target, (str, bytes)):
        # Must be a list of keys (e.g. `['entry', 'data']` instead of
        # `"entry/data"`)
        target = "/".join(["", *target])
    link = h5py.ExternalLink(other_file, target)
    parent[name] = link


async def write_run(
    nxfile: h5py.File,
    run: Container,
    results_catalog: Container,
):
    """Write a run to the HDF file as a nexus-compatiable entry.

    *node* should be the container for this run. E.g.

    """
    name = run.metadata["start"]["uid"]
    nxfile.attrs["default"] = name
    entry = nxentry(nxfile, name)
    # Create bluesky groups
    nxdata(entry, "data")
    instrument = nxinstrument(entry, "instrument")
    bluesky = nxnote(instrument, "bluesky")
    write_metadata(run.metadata, entry=entry)
    # Write stream data
    nxnote(bluesky, "streams")
    if "streams" in run.keys():
        # Older Tiled versions use an additional "streams" branch in the tree
        streams = run["streams"]
    else:
        streams = run
    async with asyncio.TaskGroup() as tg:
        coros = [
            write_event_stream(name=stream_name, node=stream_node, entry=entry)
            for stream_name, stream_node in streams.items()
        ]
        tasks = [tg.create_task(coro) for coro in coros]
        coros = [
            write_processed_stream(
                name=stream_name,
                node=stream_node,
                entry=entry,
                results_catalog=results_catalog,
            )
            for stream_name, stream_node in streams.items()
        ]
        tasks += [tg.create_task(coro) for coro in coros]
    print(tasks)
    exceptions_ = [task.result()[1] for task in tasks]
    exceptions = [exc for exc in exceptions_ if exc is not None]
    # If any exceptions were raised, we need to return them so they can be aggregated
    run_path = "/".join(run.path_parts)
    exception = (
        ExceptionGroup(f"Errors exporting raw data {run_path}.", exceptions)
        if len(exceptions) > 0
        else None
    )
    return (entry, exception)


async def write_processed_data(
    node: h5py.Group,
    run: Container,
) -> tuple[None, Exception | None]:
    """Write a run of processedresults to the HDF file as a
    NeXus-compatiable entry.

    Similar to `write_run()` except expects the basic structure to already exist.

    Parameters
    ==========
    entry
      The base NXEntry HDF5 group to which we should write.
    run
      The Tiled container with the results to write.

    """
    tasks = []
    async with asyncio.TaskGroup() as tg:
        for col_name in run.keys():
            data_key: Mapping[str, Any] = {}
            coro = write_data_key(
                col_name, data_key=data_key, stream_node=run, stream_group=node
            )
            tasks.append(tg.create_task(coro))
    # If any exceptions were raised, we need to return them so they can be aggregated
    exceptions_ = [task.result()[1] for task in tasks]
    exceptions = [exc for exc in exceptions_ if exc is not None]
    run_path = "/".join(run.path_parts)
    exception = (
        ExceptionGroup(f"Errors exporting results for {run_path}.", exceptions)
        if len(exceptions) > 0
        else None
    )
    return None, exception


def to_hdf_type(value):
    """Some objects cannot be stored as HDF5 types.

    For example, a datetime should be converted to a string.

    Complex structures, like dictionaries, are converted to JSON.

    """
    type_conversions = [
        # (old => new)
        (dt.datetime, str),
        (dict, json.dumps),
        (list, json.dumps),
    ]
    new_types = [new for old, new in type_conversions if isinstance(value, old)]
    new_type = [*new_types, lambda x: x][0]
    return new_type(value)


def write_metadata(metadata: dict[str, Any], entry: h5py.Group):
    """Write run-level metadata to the Nexus file."""
    bluesky_group = entry["instrument/bluesky"]
    md_group = nxnote(bluesky_group, "metadata")
    flattened = {
        f"{doc_name}.{key}": value
        for doc_name, doc in metadata.items()
        for key, value in doc.items()
    }
    items = [(key, value) for key, value in flattened.items() if value is not None]
    for key, value in items:
        value = to_hdf_type(value)
        nxfield(md_group, key, value)
    # Create additional convenient links
    if "start.sample_name" in md_group.keys():
        nxlink(parent=entry, name="sample_name", target=md_group["start.sample_name"])
    if "start.scan_name" in md_group.keys():
        nxlink(parent=entry, name="scan_name", target=md_group["start.scan_name"])
    if "start.plan_name" in md_group.keys():
        nxlink(parent=entry, name="plan_name", target=md_group["start.plan_name"])
        nxlink(
            parent=bluesky_group, name="plan_name", target=md_group["start.plan_name"]
        )
    if "start.uid" in md_group.keys():
        nxlink(parent=entry, name="entry_identifier", target=md_group["start.uid"])
        nxlink(
            parent=bluesky_group,
            name="uid",
            target=md_group["start.uid"],
        )
    for phase in ["start", "stop"]:
        if f"{phase}.time" in flattened.keys():
            timestamp = dt.datetime.fromtimestamp(flattened[f"{phase}.time"])
            nxfield(
                parent=entry,
                name=f"{phase}_time",
                value=timestamp.astimezone().isoformat(),
            )
    if "start.time" in flattened.keys() and "stop.time" in flattened.keys():
        nxfield(
            parent=entry,
            name="duration",
            value=flattened["stop.time"] - flattened["start.time"],
        )


def insert_data_source(parent: h5py.Group, source: DataSource):
    """Insert data into the HDF group by reading from another HDF5
    file.

    """
    # Create an empty array to hold the copied sources
    dtype_kind = source.structure["data_type"]["kind"]
    dtype_size = source.structure["data_type"]["itemsize"]
    dtype = f"{dtype_kind}{dtype_size}"
    if "value" in parent.keys():
        del parent["value"]
    ds = parent.create_dataset(
        "value",
        shape=source.structure["shape"],
        dtype=dtype,
        compression="gzip",
    )
    # Open and copy data from source files
    source_path = source.parameters["dataset"]
    assets = sorted(source.assets, key=lambda asset: asset.num)
    start = 0
    for asset in assets:
        uri = asset.data_uri
        if not uri.startswith("file://localhost"):
            raise ValueError(f"Cannot process data source uri: {uri}")
        source_file = uri.removeprefix("file://localhost")
        with h5py.File(source_file, mode="r") as src_fd:
            src_ds = src_fd[source_path]
            stop = start + src_ds.shape[0]
            try:
                ds[start:stop] = src_ds
            except Exception as exc:
                breakpoint()
        start = stop


async def write_data_key(
    col_name: str,
    data_key: Mapping[str, Any],
    stream_node: Container,
    stream_group: h5py.Group,
) -> tuple[h5py.Group, Exception | None]:
    """Load the data from the API and write it to an HDF5 group."""
    exceptions = []
    log = get_run_logger()
    stream_name = stream_node.path_parts[-1]
    data_group = nxdata(stream_group, col_name)
    ndims = len(data_key.get("shape", []))
    if col_name not in stream_node.keys():
        stream_path = "/".join(stream_node.path_parts)
        log.warning(f"Signal '{col_name}' not found in stream {stream_path}. Skipping.")
        return data_group, None
    if ndims < 3:
        # Simple array, easier to load all at once
        await rate_limit("tiled-api")
        try:
            xarr = await asyncio.to_thread(
                stream_node.read, [col_name, f"ts_{col_name}"]
            )
        except Exception as exc:
            exceptions.append(exc)
        else:
            nxfield(data_group, "value", xarr[col_name])
    else:
        array_node = stream_node[col_name]
        # Create an empty array to hold the data
        dtype = data_key.get("dtype_numpy", None)
        shape = array_node.shape
        if data_key.get("dtype", None) == "array":
            compression, chunks = ("gzip", (1, *shape[1:]))
        else:
            compression, chunks = (None, None)
        array_group = nxfield(
            data_group,
            "value",
            shape=shape,
            dtype=dtype,
            compression=compression,
            chunks=chunks,
        )
        # Load slices in parallel
        coros = [
            write_array_slice(array_node, slc, array_group) for slc in range(shape[0])
        ]
        log.info(f"Loading {ndims}-D array '{stream_name}/{col_name}'")
        try:
            async with asyncio.TaskGroup() as tg:
                tasks = [tg.create_task(coro) for coro in coros]
        except Exception as exc:
            exceptions.append(exc)
        # Read just the timestamp for setting later
        await rate_limit("tiled-api")
        try:
            xarr = await asyncio.to_thread(stream_node.read, [f"ts_{col_name}"])
        except Exception as exc:
            exceptions.append(exc)
    # Set timestamps if we can, but not every array has timestamp information
    timestamps = xarr.get(f"ts_{col_name}")
    if timestamps is not None:
        nxfield(data_group, "EPOCH", timestamps)
        nxfield(data_group, "time", timestamps - np.min(timestamps))
        data_group["time"].attrs["units"] = "s"
        data_group.attrs["axes"] = "time"
    else:
        log.info(f"Could not find timestamps for dataset '{stream_name}/{col_name}'")
    # Extra parameters
    data_group.attrs["signal"] = "value"
    if "units" in data_key.keys():
        data_group["value"].attrs["units"] = data_key["units"]
    # If any exceptions were raised, we need to return them so they can be aggregated
    data_path = "/".join([*stream_node.path_parts, col_name])
    exception = (
        ExceptionGroup(f"Errors exporting data key {data_path}.", exceptions)
        if len(exceptions) > 0
        else None
    )
    return data_group, exception


async def write_array_slice(source, slc, dest):
    await rate_limit("tiled-api")
    arr = await asyncio.to_thread(source.read, slc)
    dest[slc] = arr


async def write_event_stream(
    name: str,
    node: Container,
    entry: h5py.Group,
) -> tuple[h5py.Group, Exception | None]:
    """Write a stream to the HDF file as a nexus-compatiable entry.

    *node* should be the container for this stream. E.g.

    .. code-block:: python

        write_stream(name="primary", node=run["primary"])

    Parameters
    ==========
    name
      The name for the new HDF5 NXdata group.
    node
      The tiled container for this stream.
    entry
      The HDF5 group/file to add this stream's group to.

    Returns
    =======
    grp
      The HDF5 group used to hold this stream's data.

    """
    metadata = node.metadata
    stream_group = nxnote(entry["instrument/bluesky/streams"], name, exist_ok=True)
    # Make sure we have access to these data
    # try:
    #     internal = node["internal"].read()
    # except KeyError:
    #     # We don't have an internal dataset for some reason
    #     internal = None
    # Write all the children to disk concurrently
    data_keys = metadata["data_keys"]
    async with asyncio.TaskGroup() as tg:
        coros = [
            write_data_key(
                col_name,
                data_key,
                stream_node=node,
                stream_group=stream_group,
            )
            for col_name, data_key in data_keys.items()
        ]
        tasks = [tg.create_task(coro) for coro in coros]
    exceptions_ = [task.result()[1] for task in tasks]
    exceptions = [exc for exc in exceptions_ if exc is not None]
    # Add links to the main NXdata group
    if name == "baseline":
        # We don't want to see baseline fields in the data NXdata group
        stream_hints = {}
    else:
        stream_hints = metadata.get("hints", {})
    root_nxdata = entry["data"]
    for device, hints in stream_hints.items():
        for field in hints.get("fields", []):
            # Make sure the field name is not already used in another stream
            link_name = field if field not in root_nxdata.keys() else f"field_{name}"
            # Write the link
            link_target = "/".join([stream_group.name, field, "value"])
            try:
                nxlink(root_nxdata, link_name, link_target, soft=True)
                # root_nxdata[link_name] = NXlinkfield(stream_group[field]["value"])
            except RuntimeError:
                raise SerializationError(
                    f"Could not link hinted '{name}' field: '{field}'"
                )
    # If any exceptions were raised, we need to return them so they can be aggregated
    stream_path = "/".join(node.path_parts)
    exception = (
        ExceptionGroup(f"Errors exporting stream {stream_path}.", exceptions)
        if len(exceptions) > 0
        else None
    )
    return stream_group, exception


async def write_processed_stream(
    name: str,
    node: Container,
    entry: h5py.Group,
    results_catalog: Container | None,
) -> tuple[h5py.Group | None, Exception | None]:
    """Write a stream to the HDF file as a nexus-compatiable entry.

    *node* should be the container for this stream. E.g.

    .. code-block:: python

        write_stream(name="primary", node=run["primary"])

    Parameters
    ==========
    name
      The name for the new HDF5 NXdata group.
    node
      The tiled container for the source stream.
    entry
      The HDF5 group/file to add this stream's group to.
    results_catalog
      A tiled container in which to search for the processed results
      for this stream (*node*).

    Returns
    =======
    grp
      The HDF5 group used to hold this stream's data.
    exception
      An exception that was thrown, if any.

    """
    if results_catalog is None:
        log.debug("No processed catalog. Skipping.")
        return (None, None)
    if "uid" not in node.metadata:
        log.warning(f"No UID in node metadata for {node.uri}. Skipping.")
        return (None, None)
    # Retrieve processed datasets
    processed_search = results_catalog.search(Eq("stream", node.metadata["uid"]))
    processed = processed_search.values() if processed_search is not None else []
    if len(processed) == 0:
        log.info(f"No processed data found for stream {node.uri}")
        return (None, None)
    # Prepare the HDF5 file
    processed_note = nxnote(entry, "processed", exist_ok=True)
    stream_name = node.path_parts[-1]
    stream_group = nxnote(processed_note, stream_name, exist_ok=True)
    # Write data
    coros = [write_processed_data(node=stream_group, run=run) for run in processed]
    async with asyncio.TaskGroup() as tg:
        tasks = [tg.create_task(coro) for coro in coros]
    exceptions_ = [task.result()[1] for task in tasks]
    exceptions = [exc for exc in exceptions_ if exc is not None]
    # Add links to the main NXdata group
    if name == "baseline":
        # We don't want to see baseline fields in the data NXdata group
        processed_hints = []
    else:
        processed_hints = [
            hint for run in processed for hint in run.metadata.get("hints", [])
        ]
    root_nxdata = entry["data"]
    for field in processed_hints:
        # Make sure the field name is not already used in another stream
        link_name = field if field not in root_nxdata.keys() else f"field_{name}"
        # Write the link
        link_target = "/".join([stream_group.name, field, "value"])
        try:
            nxlink(root_nxdata, link_name, link_target, soft=True)
            # root_nxdata[link_name] = NXlinkfield(stream_group[field]["value"])
        except RuntimeError:
            raise SerializationError(f"Could not link hinted '{name}' field: '{field}'")
    # If any exceptions were raised, we need to return them so they can be aggregated
    stream_path = "/".join(node.path_parts)
    exception = (
        ExceptionGroup(f"Errors exporting stream {stream_path}.", exceptions)
        if len(exceptions) > 0
        else None
    )
    return stream_group, exception


@task(tags=["export"], retries=1, retry_delay_seconds=10, retry_jitter_factor=3)
async def serialize_hdf(
    buff: IO[bytes] | Path,
    run: Container,
    results_catalog: Container | None = None,
):
    """Encode a bluesky run into an HDF5 file with NeXus annotations.

    Follows the NeXuS XAS spectroscopy definition.

    """
    log = get_run_logger()
    if isinstance(buff, BytesIO):
        buff.seek(0)
    h5_mode = "a"
    log.info(f"Opening file '{buff}', in mode '{h5_mode}'")
    uid = run.metadata.get("start", {}).get("uid", "")
    with h5py.File(buff, mode=h5_mode) as nxfile:
        await create_link_artifact(
            key=f"export-{uid or '<Unknown UID>'}-hdf",
            link=f"file://{nxfile.filename}",
            description=f"# Exported HDF5 File\n\nRun UID: '{uid}'.\n",
        )
        # Write data entry to the nexus file
        return await write_run(nxfile=nxfile, run=run, results_catalog=results_catalog)


def build_file_name(metadata: Mapping[str, Any], extension=".hdf") -> str:
    """Build the name of the target HDF5 file based on metadata."""
    start_doc = metadata.get("start", {})
    start_time = dt.datetime.fromtimestamp(start_doc.get("time", 0))
    sample_name = start_doc.get("sample_name")
    scan_name = start_doc.get("scan_name")
    plan_name = start_doc.get("plan_name")
    uid_base = start_doc.get("uid", "").split("-")[0]
    bits = [
        start_time.strftime("%Y%m%d%H%M"),
        sample_name,
        scan_name,
        plan_name,
        uid_base,
    ]
    bits = [bit for bit in bits if bit not in ["", None]]
    base_name = "-".join(bits)
    base_name = re.sub(r"[ ]", "_", base_name)
    base_name = re.sub(r"[/]", "", base_name)
    return f"{base_name}{extension}"
