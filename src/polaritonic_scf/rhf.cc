/* 
 *  @BEGIN LICENSE
 * 
 *  Hilbert: a space for quantum chemistry plugins to Psi4 
 * 
 *  Copyright (c) 2020 by its authors (LICENSE).
 * 
 *  The copyrights for code used from other parties are included in
 *  the corresponding files.
 * 
 *  This program is free software: you can redistribute it and/or modify
 *  it under the terms of the GNU Lesser General Public License as published by
 *  the Free Software Foundation, either version 3 of the License, or
 *  (at your option) any later version.
 * 
 *  This program is distributed in the hope that it will be useful,
 *  but WITHOUT ANY WARRANTY; without even the implied warranty of
 *  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 *  GNU Lesser General Public License for more details.
 * 
 *  You should have received a copy of the GNU Lesser General Public License
 *  along with this program.  If not, see http://www.gnu.org/licenses/.
 * 
 *  @END LICENSE
 */

#include <psi4/psi4-dec.h>
#include <psi4/liboptions/liboptions.h>
#include <psi4/libpsio/psio.hpp>

#include <psi4/libmints/wavefunction.h>
#include <psi4/libmints/mintshelper.h>
#include <psi4/libmints/matrix.h>
#include <psi4/libmints/vector.h>
#include <psi4/libmints/basisset.h>
#include <psi4/lib3index/dftensor.h>
#include <psi4/libqt/qt.h>

// jk object
#include <psi4/libfock/jk.h>

// diis solver
#include <misc/diis.h>

#include "rhf.h"

#include <algorithm>
#include <vector>

namespace {
size_t matrix_storage(const std::shared_ptr<psi::Matrix>& matrix) {
    size_t size = 0;
    for (int h = 0; h < matrix->nirrep(); ++h)
        size += static_cast<size_t>(matrix->rowspi()[h]) * matrix->colspi()[h ^ matrix->symmetry()];
    return size;
}
std::vector<double> pack_matrix(const std::shared_ptr<psi::Matrix>& matrix) {
    std::vector<double> packed(matrix_storage(matrix));
    size_t offset = 0;
    for (int h = 0; h < matrix->nirrep(); ++h) {
        size_t size = static_cast<size_t>(matrix->rowspi()[h]) * matrix->colspi()[h ^ matrix->symmetry()];
        if (size) std::copy(matrix->pointer(h)[0], matrix->pointer(h)[0] + size, packed.begin() + offset);
        offset += size;
    }
    return packed;
}
void unpack_matrix(const std::vector<double>& packed, const std::shared_ptr<psi::Matrix>& matrix) {
    size_t offset = 0;
    for (int h = 0; h < matrix->nirrep(); ++h) {
        size_t size = static_cast<size_t>(matrix->rowspi()[h]) * matrix->colspi()[h ^ matrix->symmetry()];
        if (size) std::copy(packed.begin() + offset, packed.begin() + offset + size, matrix->pointer(h)[0]);
        offset += size;
    }
}
std::shared_ptr<psi::Matrix> occupied_orbitals(const std::shared_ptr<psi::Matrix>& C,
                                               const psi::Dimension& occupied) {
    auto result = std::make_shared<psi::Matrix>("Occupied orbitals", C->rowspi(), occupied);
    for (int h = 0; h < C->nirrep(); ++h) {
        if (occupied[h] == 0) continue;
        for (int row = 0; row < C->rowspi()[h]; ++row)
            std::copy(C->pointer(h)[row], C->pointer(h)[row] + occupied[h], result->pointer(h)[row]);
    }
    return result;
}
}

namespace hilbert{ 

PolaritonicRHF::PolaritonicRHF(std::shared_ptr<Wavefunction> reference_wavefunction, Options& options_):
    PolaritonicHF(reference_wavefunction,options_) {
    common_init();
}

PolaritonicRHF::~PolaritonicRHF() {
}

void PolaritonicRHF::common_init() {

    outfile->Printf("\n\n");
    outfile->Printf( "        *******************************************************\n");
    outfile->Printf( "        *                                                     *\n");
    outfile->Printf( "        *                                                     *\n");
    outfile->Printf( "        *    Polaritonic RHF                                  *\n");
    outfile->Printf( "        *                                                     *\n");
    outfile->Printf( "        *                                                     *\n");
    outfile->Printf( "        *******************************************************\n");

    same_a_b_orbs_ = true;
    same_a_b_dens_ = true;

    // check SCF type
    if ( options_.get_str("SCF_TYPE") != "DF" && options_.get_str("SCF_TYPE") != "CD" && options_.get_str("SCF_TYPE") != "PK") {
        throw PsiException("invalid SCF_TYPE for qed-rhf",__FILE__,__LINE__);
    }

    // ensure closed shell
    if ( nalpha_ != nbeta_ ) {
        throw PsiException("polaritonic rhf only works for closed shells",__FILE__,__LINE__);
    }

    // this code only works in the coheren-state basis
    if ( !options_.get_bool("USE_COHERENT_STATE_BASIS") ) {
        // but there is only a problem if we are relaxing the orbitals:
        if ( options_.get_bool("QED_USE_RELAXED_ORBITALS") ) {
            throw PsiException("polaritonic uhf can only relax orbitals within the coherent-state basis", __FILE__, __LINE__);
        }
    }

}

double PolaritonicRHF::compute_energy() {

    // grab the one-electron integrals from MintsHelper:
    std::shared_ptr<MintsHelper> mints (new MintsHelper(reference_wavefunction_));

    // one-electron kinetic energy integrals
    std::shared_ptr<Matrix> T = mints->so_kinetic();

    // one-electron potential energy integrals
    std::shared_ptr<Matrix> V = mints->so_potential();

    // build the core hamiltonian
    std::shared_ptr<Matrix> h = (std::shared_ptr<Matrix>)(new Matrix(T));
    h->add(V);

    // get primary basis:
    std::shared_ptr<BasisSet> primary = reference_wavefunction_->get_basisset("ORBITAL");

    // JK object
    std::shared_ptr<JK> jk;

    int nQ = 0;
    if ( options_.get_str("SCF_TYPE") == "DF" ) {

        // get auxiliary basis:
        std::shared_ptr<BasisSet> auxiliary = reference_wavefunction_->get_basisset("DF_BASIS_SCF");

        // total number of auxiliary basis functions
        nQ = auxiliary->nbf();

        //std::shared_ptr<DiskDFJK> myjk = (std::shared_ptr<DiskDFJK>)(new DiskDFJK(primary,auxiliary,options_));
        jk = (std::shared_ptr<DiskDFJK>)(new DiskDFJK(primary,auxiliary,options_));

    }else if ( options_.get_str("SCF_TYPE") == "CD" ) {

        jk = (std::shared_ptr<CDJK>)(new CDJK(primary,options_,options_.get_double("CHOLESKY_TOLERANCE")));

    }else if ( options_.get_str("SCF_TYPE") == "PK" ) {

        jk = (std::shared_ptr<PKJK>)(new PKJK(primary,options_));
    }

    // memory for jk (say, 80% of what is available)
    jk->set_memory(0.8 * memory_);

    // integral cutoff
    jk->set_cutoff(options_.get_double("INTS_TOLERANCE"));

    // Do J/K, Not wK 
    jk->set_do_J(true);
    jk->set_do_K(true);
    jk->set_do_wK(false);

    jk->initialize();

    // grab some input options_
    double e_convergence = options_.get_double("E_CONVERGENCE");
    double d_convergence = options_.get_double("D_CONVERGENCE");
    int maxiter          = options_.get_int("MAXITER");

    outfile->Printf("\n");
    outfile->Printf("    No. basis functions:            %5i\n",nso_);
    if ( options_.get_str("SCF_TYPE") == "DF" ) {
        outfile->Printf("    No. auxiliary basis functions:  %5i\n",nQ);
    }else if ( options_.get_str("SCF_TYPE") == "CD" ) {
        outfile->Printf("    cholesky_tolerance:             %5le\n",options_.get_double("CHOLESKY_TOLERANCE"));
    }
    outfile->Printf("    No. electrons:                  %5i\n",nalpha_ + nbeta_);
    outfile->Printf("    e_convergence:             %10.3le\n",e_convergence);
    outfile->Printf("    d_convergence:             %10.3le\n",d_convergence);
    outfile->Printf("    maxiter:                        %5i\n",maxiter);
    outfile->Printf("\n");
    outfile->Printf("\n");

    // allocate memory for eigenvectors and eigenvalues of the overlap matrix
    auto Shalf = S_->clone();
    Shalf->power(-0.5);

    // allocate memory for F' and its eigenvectors and eigenvalues
    auto Fevec = Fa_->clone();
    std::shared_ptr<Matrix> Fprime ( new Matrix(Fa_) );

/*
    // core guess ... shouldn't be necessary since we're starting from an existing reference

    // form F' = ST^(-1/2) F S^(-1/2), where F = h
    Fa_->copy(h);
    Fprime->transform(Shalf);

    // diagonalize F' to obtain C'
    Fprime->diagonalize(Fevec,Feval,ascending);

    // Find C = S^(-1/2)C'
    Ca_->gemm(false,false,1.0,Shalf,Fevec,0.0);

    // Construct density from C
    C_DGEMM('n','t',nso_,nso_,nalpha_,1.0,&(Ca_->pointer()[0][0]),nso_,&(Ca_->pointer()[0][0]),nso_,0.0,&(Fprime->pointer()[0][0]),nso_);
    Da_->copy(Fprime);
*/

    if ( !options_.get_bool("QED_USE_RELAXED_ORBITALS") && !use_coherent_state_basis_ ) {
        throw PsiException("QED_USE_RELAXED_ORBITALS false is not compatible with USE_COHERENT_STATE_BASIS false",__FILE__,__LINE__);
    }

    energy_  = enuc_;
    if ( options_.get_bool("QED_USE_RELAXED_ORBITALS") ) {
        energy_  += average_electric_dipole_self_energy_;
    }
    energy_ += Da_->vector_dot(h);
    energy_ += Da_->vector_dot(Fa_);

    // SCF iterations

    double e_last    = 0.0;
    double dele      = 0.0;
    double gnorm     = 0.0;

    outfile->Printf("\n");
    outfile->Printf("    Guess energy:  %20.12lf\n",energy_);
    outfile->Printf("\n");
    outfile->Printf("    ==>  Begin SCF Iterations <==\n");
    outfile->Printf("\n");
    outfile->Printf("    ");
    outfile->Printf(" Iter ");
    outfile->Printf("              energy ");
    outfile->Printf("                  dE ");
    outfile->Printf("         RMS |[F,P]| ");
    outfile->Printf("\n");

    std::shared_ptr<DIIS> diis (new DIIS(matrix_storage(Fprime)));

    int iter = 0;
    do {

        e_last = energy_;

        // grab occupied orbitals (the first nalpha)
        auto myC = occupied_orbitals(Ca_, nalphapi_);

        // push occupied orbitals onto JK object
        std::vector< std::shared_ptr<Matrix> >& C_left  = jk->C_left();
        C_left.clear();
        C_left.push_back(myC);

        // form J/K
        jk->compute();

        // form F = h + 2*J - K 
        Fa_->copy(jk->J()[0]);
        Fa_->scale(2.0);
        Fa_->subtract(jk->K()[0]);

        std::shared_ptr<Matrix> oei (new Matrix(h));

        if ( n_photon_states_ > 1 || options_.get_bool("USE_COHERENT_STATE_BASIS") ) {

            update_cavity_terms();

            // dipole self energy ... ignore if not relaxing the orbitals

            if ( options_.get_bool("QED_USE_RELAXED_ORBITALS") ) {

                // e-n term 
                if (oei->symmetry() == scaled_e_n_dipole_squared_->symmetry())
                    oei->axpy(1.0,scaled_e_n_dipole_squared_);

                // one-electron part of e-e term 
                oei->axpy(-1.0,quadrupole_scaled_sum_);
                //Fa_->subtract(quadrupole_scaled_sum_);

                // two-electron part of e-e term (J)
                double scaled_mu = Da_->symmetry() == dipole_scaled_sum_->symmetry()
                                           ? Da_->vector_dot(dipole_scaled_sum_) : 0.0;
                if (scaled_mu != 0.0) Fa_->axpy(2.0 * scaled_mu,dipole_scaled_sum_);

                // two-electron part of e-e term (K)

                // Kpq += mu_pr * mu_qs * Drs
                auto tmp = std::make_shared<Matrix>("dipole density", dipole_scaled_sum_->rowspi(),
                                                    Da_->colspi(),
                                                    dipole_scaled_sum_->symmetry() ^ Da_->symmetry());
                tmp->gemm(false, false, 1.0, dipole_scaled_sum_, Da_, 0.0);
                Fa_->gemm(false, true, -1.0, tmp, dipole_scaled_sum_, 1.0);
            }
        }
        Fa_->add(oei);

        // Construct density from C
        Da_->gemm(false, true, 1.0, myC, myC, 0.0);

        // evaluate the current energy, E = D(H+F) + Enuc
        energy_  = enuc_;
        if ( options_.get_bool("QED_USE_RELAXED_ORBITALS") ) {
            energy_  += average_electric_dipole_self_energy_;
        }
        energy_ += Da_->vector_dot(oei);
        energy_ += Da_->vector_dot(Fa_);

        // dele
        dele = energy_ - e_last;

        // form F' = ST^(-1/2) F S^(-1/2)
        Fprime->copy(Fa_);
        Fprime->transform(Shalf);

        // The error vector in DIIS for SCF is defined as 
        // the orbital gradient, in the orthonormal basis:
        // 
        // ST^{-1/2} [FDS - SDF] S^{-1/2}
        std::shared_ptr<Matrix> grad = OrbitalGradient(Da_,Fa_,Shalf);

        // We will use the RMS of the orbital gradient 
        // to monitor convergence.
        gnorm = grad->rms();

        // DIIS extrapolation
        auto packed_f = pack_matrix(Fprime);
        auto packed_g = pack_matrix(grad);
        diis->WriteVector(packed_f.data());
        diis->WriteErrorVector(packed_g.data());
        diis->Extrapolate(packed_f.data());
        unpack_matrix(packed_f, Fprime);

        // Diagonalize F' to obtain C'
        Fprime->diagonalize(Fevec,epsilon_a_,ascending);

        // Find C = S^(-1/2)C'
        Ca_->gemm(false,false,1.0,Shalf,Fevec,0.0);

        outfile->Printf("    %5i %20.12lf %20.12lf %20.12lf\n",iter,energy_,dele,gnorm); 

        iter++;
        if ( iter > maxiter ) break;

    }while(fabs(dele) > e_convergence || gnorm > d_convergence );

    outfile->Printf("\n");
    if ( iter > maxiter && options_.get_bool("FAIL_ON_MAXITER") ){
        throw PsiException("Maximum number of iterations exceeded!",__FILE__,__LINE__);
    } else if ( iter > maxiter ) {
        outfile->Printf("    SCF iterations did not converge!\n");
    } else {
        outfile->Printf("    SCF iterations converged!\n");
    }
    outfile->Printf("\n");

    // evaluate dipole self energy
    if ( n_photon_states_ > 1 ) {
        evaluate_dipole_self_energy();
    }

    evaluate_dipole_variance();

    outfile->Printf("    * Polaritonic RHF total energy: %20.12lf\n",energy_);

    Process::environment.globals["SCF TOTAL ENERGY"] = energy_;

    Process::environment.globals["CURRENT ENERGY"] = energy_;

    // update cavity terms once more
    if ( n_photon_states_ > 1 ) {
        update_cavity_terms();
    }

    // print orbital energies
    epsilon_a_->print();

    // copy alpha to beta 
    epsilon_b_->copy(*epsilon_a_.get());
    Cb_->copy(Ca_);
    Fb_->copy(Fa_);
    Db_->copy(Da_);

    return energy_;

}

} // End namespaces
