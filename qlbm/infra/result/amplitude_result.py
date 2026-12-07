"""Implementation of the :class:`.QBMResult`. for :class:`AmplitudeLattice`-based algorithms."""

import re
from os import listdir
from typing import Dict

import numpy as np
import vtk
from typing_extensions import override
from vtkmodules.util import numpy_support

from qlbm.lattice.lattices.base import AmplitudeLattice

from .base import QBMResult


class AmplitudeResult(QBMResult):
    """
    Implementation of the :class:`.QBMResult` for lattices inheriting from :class:`.AmplitudeLattice`.

    Processes counts sampled from :class:`.GridMeasurement` primitives.

    =========================== ======================================================================
    Attribute                   Summary
    =========================== ======================================================================
    :attr:`lattice`             The :class:`.AmplitudeLattice` of the simulated system.
    :attr:`directory`           The directory to which the results outputs data to.
    :attr:`output_file_name`    The root name for files containing time step artifacts, by default "step".
    =========================== ======================================================================
    """

    num_steps: int
    """The time step to which this result corresponds."""

    directory: str
    """The output directory for the results."""

    output_file_name: str
    """The name of the file to output the artifacts to."""

    lattice: AmplitudeLattice
    """The lattice the result corresponds to."""

    def __init__(
        self,
        lattice: AmplitudeLattice,
        directory: str,
        output_file_name: str = "step",
    ) -> None:
        super().__init__(lattice, directory, output_file_name)

    @override
    def save_timestep_counts(
        self,
        counts: Dict[str, float],
        timestep: int,
        create_vis: bool = True,
        save_array: bool = False,
    ):
        if getattr(self.lattice, "boundary_oracles", None):
            # ABGridMeasurement maps x bits first, then y; Qiskit prints MSB first.
            shape = tuple(n + 1 for n in self.lattice.num_gridpoints)
            count_history = np.zeros(shape)
            widths = [n.bit_length() for n in self.lattice.num_gridpoints]
            for bitstring, count_value in counts.items():
                value = int(bitstring.replace(" ", ""), 2)
                coords = []
                for width in widths:
                    coords.append(value & (2**width - 1))
                    value >>= width
                count_history[tuple(coords)] += count_value
            self.save_timestep_array(
                count_history,
                timestep,
                create_vis=create_vis,
                save_counts_array=save_array,
            )
            return

        dimension_bit_counts = (
            self.lattice.num_gridpoints[0].bit_length(),
            self.lattice.num_gridpoints[0].bit_length()
            + self.lattice.num_gridpoints[1].bit_length()
            if self.lattice.num_dims > 1
            else 0,
            self.lattice.num_gridpoints[0].bit_length()
            + self.lattice.num_gridpoints[1].bit_length()
            + self.lattice.num_gridpoints[2].bit_length()
            if self.lattice.num_dims > 2
            else 0,
        )

        if self.lattice.num_dims == 1:
            # The second dimension is a dirty rendering trick for VTK and ParaView
            count_history = np.zeros((self.lattice.num_gridpoints[0] + 1, 2))
            num_grid_bits = self.lattice.num_grid_qubits
            for count in counts:
                x = int(count[-num_grid_bits:], 2)
                velocity_bits = count[:-num_grid_bits]
                rest_bonus = (
                    int(velocity_bits == "0" * self.lattice.num_velocity_qubits)
                    if velocity_bits
                    else 0
                )
                # Another dirty rendering trick for VTK and ParaView
                count_history[x][0] += counts[count] * (1 + rest_bonus)
                count_history[x][1] += counts[count] * (1 + rest_bonus)

        elif self.lattice.num_dims == 2:
            count_history = np.zeros(
                (self.lattice.num_gridpoints[0] + 1, self.lattice.num_gridpoints[1] + 1)
            )

            for count in counts:
                x = int(count[: dimension_bit_counts[0]], 2)
                y = int(
                    count[dimension_bit_counts[0] : dimension_bit_counts[1]],
                    2,
                )
                count_history[x][y] = counts[count]

        elif self.lattice.num_dims == 3:
            count_history = np.zeros(  # type: ignore
                (
                    self.lattice.num_gridpoints[0] + 1,
                    self.lattice.num_gridpoints[1] + 1,
                    self.lattice.num_gridpoints[2] + 1,
                )
            )

            for count in counts:
                x = int(count[: dimension_bit_counts[0]], 2)
                y = int(
                    count[dimension_bit_counts[0] : dimension_bit_counts[1]],
                    2,
                )
                z = int(
                    count[dimension_bit_counts[1] : dimension_bit_counts[2]],
                    2,
                )
                count_history[x][y][z] = counts[count]

        self.save_timestep_array(
            count_history if self.lattice.num_dims > 1 else np.transpose(count_history),
            timestep,
            create_vis=create_vis,
            save_counts_array=save_array,
        )

    @override
    def visualize_all_numpy_data(self):
        # Filter the algorithm output files
        r = re.compile("[a-zA-Z0-9]+_[0-9]+.csv")
        for data_file_name in filter(r.match, listdir(self.directory)):
            data = np.genfromtxt(
                f"{self.directory}/{data_file_name}",
                dtype=None,
                delimiter=",",
                autostrip=True,
            )
            vtk_data = numpy_support.numpy_to_vtk(
                num_array=data, deep=True, array_type=vtk.VTK_FLOAT
            )
            img = vtk.vtkImageData()
            img.SetDimensions(
                self.lattice.num_gridpoints[0] + 1,
                self.lattice.num_gridpoints[1] + 1 if self.lattice.num_dims > 1 else 1,
                self.lattice.num_gridpoints[2] + 1 if self.lattice.num_dims > 2 else 1,
            )
            img.GetPointData().SetScalars(vtk_data)

            writer = vtk.vtkXMLImageDataWriter()
            writer.SetFileName(
                f"{self.paraview_dir}/{data_file_name.split('.')[0]}.vti"
            )
            writer.SetInputData(img)
            writer.Write()
