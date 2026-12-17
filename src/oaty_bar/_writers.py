from collections.abc import AsyncIterator
from functools import partial
from uuid import uuid7 as new_uuid

import pyarrow
import xarray as xr
from anyio import to_thread
from tiled.client.container import Container
from tiled.structures.core import Spec

from ._data_sources import datapipe


@datapipe
async def write_results(data: AsyncIterator[xr.Dataset], catalog: Container):
    """Write Xarray result data to a Tiled results catalog."""
    containers = {}
    async for dataset in data:
        source_client = dataset.attrs["source_client"]
        source_path = "/".join(source_client.path_parts)
        # Figure out what kinds of signals we need to store
        source_keys = list(source_client.keys())
        source_keys = [
            key for key, arr in dataset.data_vars.items() if key in source_keys
        ]
        array_keys = [
            key
            for key, arr in dataset.data_vars.items()
            if arr.ndim > 1 and key not in source_keys
        ]
        internal_keys = [
            key
            for key in dataset.data_vars.keys()
            if key not in array_keys and key not in source_keys
        ]
        new_keys = set(array_keys + internal_keys)
        if len(array_keys) == 0 and len(internal_keys) == 0:
            # No data to write, just move on
            continue
        # Save the seq_num column so we can align data later
        if "index" in internal_keys:
            internal_keys.remove("index")
        internal_keys.append("seq_num")
        # Create a new composite container to hold the results if needed
        if source_path not in containers:
            metadata = {
                "uid": new_uuid(),
                "run_start": source_client.parent.metadata["start"]["uid"],
                "stream": source_client.metadata["uid"],
            }
            create_container = partial(
                catalog.create_container,
                metadata["uid"],
                metadata=metadata,
                specs=[Spec("composite")],
            )
            containers[source_path] = await to_thread.run_sync(create_container)
        results_client = containers[source_path]
        # Write arrays to the server
        index = int(dataset["index"].data[0])
        for key in array_keys:
            array = dataset[key].data
            if key not in results_client:
                # New array
                write_array = partial(results_client.write_array, array, key=key)
                await to_thread.run_sync(write_array)
            else:
                # Add to existing array
                patch_array = partial(
                    results_client[key].patch, array, offset=index, extend=True
                )
                await to_thread.run_sync(patch_array)
        # Write tabular data to the server
        if len(internal_keys) > 0:
            table = pyarrow.Table.from_pandas(dataset[internal_keys].to_dataframe())
            if "internal" not in results_client.base.keys():
                create_table = partial(
                    results_client.create_appendable_table,
                    schema=table.schema,
                    key="internal",
                )
                await to_thread.run_sync(create_table)
            append_partition = partial(
                results_client.base["internal"].append_partition, 0, table
            )
            await to_thread.run_sync(append_partition)
        # Update metadata in case there are any new child clients
        old_hints = set(results_client.metadata.get("hints", []))
        new_hints = dataset.attrs.get("hints", set()) & new_keys
        result_hints = old_hints | new_hints
        if old_hints != result_hints:
            results_client.update_metadata({"hints": list(result_hints)})
        # All done with the writing
        dataset.attrs["results_client"] = results_client
        yield dataset
