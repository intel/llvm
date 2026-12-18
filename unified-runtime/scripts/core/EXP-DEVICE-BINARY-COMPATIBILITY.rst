<%
    OneApi=tags['$OneApi']
    x=tags['$x']
    X=x.upper()
%>

.. _experimental-device-binary-compatibility:

================================================================================
Device Binary Compatibility
================================================================================

.. warning::

    Experimental features:

    *   May be replaced, updated, or removed at any time.
    *   Do not require maintaining API/ABI stability of their own additions over
        time.
    *   Do not require conformance testing of their own additions.


Motivation
--------------------------------------------------------------------------------

A device binary may contain native code for several devices and intermediate
language that the driver can compile for others. ${x}DeviceSelectBinary only
knows the target string of a binary, so it cannot tell whether the driver can
actually load a given binary on a device. This extension lets the user ask the
adapter whether a binary is compatible with a device before creating a program
from it, e.g. to choose between several device images.

On Level Zero, the check is done with ``zeModuleCheckCompatibility``.

API
--------------------------------------------------------------------------------

Enums
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
* ${x}_exp_device_binary_format_t
    * ${X}_EXP_DEVICE_BINARY_FORMAT_NATIVE
    * ${X}_EXP_DEVICE_BINARY_FORMAT_IL

Functions
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
* ${x}DeviceCheckBinaryCompatibilityExp

Changelog
--------------------------------------------------------------------------------

+-----------+---------------------------------------------+
| Revision  | Changes                                     |
+===========+=============================================+
| 1.0       | Initial Draft                               |
+-----------+---------------------------------------------+

Support
--------------------------------------------------------------------------------

Whether the check is supported may depend on the driver, so there is no device
query for this feature. Adapters that cannot perform the check return
${X}_RESULT_ERROR_UNSUPPORTED_FEATURE from
${x}DeviceCheckBinaryCompatibilityExp.

Contributors
--------------------------------------------------------------------------------

* Nikita Kornev `nikita.kornev@intel.com <nikita.kornev@intel.com>`_
